using System.Text;
using System.Text.Json;
using LocalAsr.Abstractions;
using LocalAsr.Exceptions;

namespace LocalAsr.Tokenization;

internal sealed class BpeTokenizer : ITokenizer
{
    private byte[]?[] _tokenBytes = Array.Empty<byte[]?>();
    private readonly Dictionary<string, int> _specialTokenIds = new();
    private readonly Dictionary<string, int> _languageTokenIds = new();
    private readonly Dictionary<int, string> _languageByToken = new();
    private int[] _suppress = Array.Empty<int>();
    private int[] _beginSuppress = Array.Empty<int>();

    public int VocabSize { get; private set; }
    public int StartOfTranscriptToken { get; private set; }
    public int EndOfTextToken { get; private set; }
    public int TranscribeToken { get; private set; }
    public int NoTimestampsToken { get; private set; }
    public int TimestampBeginToken { get; private set; }

    public IReadOnlyCollection<int> LanguageTokens => _languageByToken.Keys;
    public IReadOnlyCollection<int> SuppressTokens => _suppress;
    public IReadOnlyCollection<int> BeginSuppressTokens => _beginSuppress;

    public async Task LoadVocabularyAsync(string modelDirectory, CancellationToken cancellationToken = default)
    {
        var tokenizerPath = Path.Combine(modelDirectory, "tokenizer.json");
        var configPath = Path.Combine(modelDirectory, "generation_config.json");
        foreach (var path in new[] { tokenizerPath, configPath })
            if (!File.Exists(path))
                throw new WhisperFileNotFoundException($"File not found: {path}", path);

        try
        {
            await using (var stream = File.OpenRead(tokenizerPath))
            using (var doc = await JsonDocument.ParseAsync(stream, cancellationToken: cancellationToken))
                ParseTokenizer(doc.RootElement);

            await using (var stream = File.OpenRead(configPath))
            using (var doc = await JsonDocument.ParseAsync(stream, cancellationToken: cancellationToken))
                ParseGenerationConfig(doc.RootElement);
        }
        catch (Exception ex) when (ex is JsonException or KeyNotFoundException or InvalidOperationException
                                   or FormatException)
        {
            throw new InvalidModelException("Tokenizer files have an unexpected format.", ex);
        }
    }

    private void ParseTokenizer(JsonElement root)
    {
        var vocab = root.GetProperty("model").GetProperty("vocab");
        var added = root.GetProperty("added_tokens");

        int maxId = -1;
        foreach (var p in vocab.EnumerateObject()) maxId = Math.Max(maxId, p.Value.GetInt32());
        foreach (var t in added.EnumerateArray()) maxId = Math.Max(maxId, t.GetProperty("id").GetInt32());

        VocabSize = maxId + 1;
        _tokenBytes = new byte[]?[VocabSize];

        var byteDecoder = BuildByteDecoder();
        foreach (var p in vocab.EnumerateObject())
        {
            var bytes = new byte[p.Name.Length];
            for (int i = 0; i < bytes.Length; i++)
            {
                if (!byteDecoder.TryGetValue(p.Name[i], out bytes[i]))
                    throw new InvalidModelException($"Token contains an unknown character: '{p.Name}'.");
            }
            _tokenBytes[p.Value.GetInt32()] = bytes;
        }

        _specialTokenIds.Clear();
        foreach (var t in added.EnumerateArray())
        {
            int id = t.GetProperty("id").GetInt32();
            _specialTokenIds[t.GetProperty("content").GetString()!] = id;
            _tokenBytes[id] = null;
        }

        StartOfTranscriptToken = Special("<|startoftranscript|>");
        EndOfTextToken = Special("<|endoftext|>");
        TranscribeToken = Special("<|transcribe|>");
        NoTimestampsToken = Special("<|notimestamps|>");
        TimestampBeginToken = Special("<|0.00|>");
    }

    private void ParseGenerationConfig(JsonElement root)
    {
        _languageTokenIds.Clear();
        _languageByToken.Clear();

        if (root.TryGetProperty("lang_to_id", out var langs))
        {
            foreach (var p in langs.EnumerateObject())
            {
                var code = p.Name.Trim('<', '|', '>');
                int id = p.Value.GetInt32();
                _languageTokenIds[code] = id;
                _languageByToken[id] = code;
            }
        }
        if (_languageTokenIds.Count == 0)
            throw new InvalidModelException("The model has no language tokens (a multilingual Whisper model is required).");

        _suppress = ReadIntArray(root, "suppress_tokens");
        _beginSuppress = ReadIntArray(root, "begin_suppress_tokens");
    }

    private static int[] ReadIntArray(JsonElement root, string name) =>
        root.TryGetProperty(name, out var arr) && arr.ValueKind == JsonValueKind.Array
            ? arr.EnumerateArray().Select(e => e.GetInt32()).ToArray()
            : Array.Empty<int>();

    private int Special(string name) =>
        _specialTokenIds.TryGetValue(name, out var id)
            ? id
            : throw new InvalidModelException($"The tokenizer is missing the special token {name}.");

    public int[] GetInitialPromptTokens(string language, bool returnTimestamps)
    {
        var code = language.Trim().Trim('<', '|', '>').ToLowerInvariant();
        if (!_languageTokenIds.TryGetValue(code, out var languageToken))
            throw new ArgumentException($"Language '{language}' is not supported by the model.", nameof(language));

        var prompt = new List<int> { StartOfTranscriptToken, languageToken, TranscribeToken };
        if (!returnTimestamps) prompt.Add(NoTimestampsToken);
        return prompt.ToArray();
    }

    public string GetLanguageCode(int token) =>
        _languageByToken.TryGetValue(token, out var code) ? code : string.Empty;

    public bool IsEndOfText(int token) => token == EndOfTextToken;

    public bool IsTimestamp(int token) => token >= TimestampBeginToken && token < VocabSize;

    public double TimestampToSeconds(int token) => (token - TimestampBeginToken) * 0.02;

    public string Decode(IReadOnlyList<int> tokens)
    {
        using var buffer = new MemoryStream();
        foreach (var id in tokens)
        {
            if ((uint)id >= (uint)_tokenBytes.Length) continue;
            var bytes = _tokenBytes[id];
            if (bytes is not null) buffer.Write(bytes, 0, bytes.Length);
        }
        return Encoding.UTF8.GetString(buffer.GetBuffer(), 0, (int)buffer.Length);
    }

    private static Dictionary<char, byte> BuildByteDecoder()
    {
        var bytes = new List<int>();
        for (int b = '!'; b <= '~'; b++) bytes.Add(b);
        for (int b = 0xA1; b <= 0xAC; b++) bytes.Add(b);
        for (int b = 0xAE; b <= 0xFF; b++) bytes.Add(b);

        var chars = new List<int>(bytes);
        int extra = 0;
        for (int b = 0; b < 256; b++)
        {
            if (bytes.Contains(b)) continue;
            bytes.Add(b);
            chars.Add(256 + extra++);
        }

        var map = new Dictionary<char, byte>();
        for (int i = 0; i < bytes.Count; i++) map[(char)chars[i]] = (byte)bytes[i];
        return map;
    }
}
