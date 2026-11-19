using System.Text.Json;
using LocalAsr.Tokenization;

var dir = args.Length > 0 ? args[0] : "models/whisper-small";
var tok = new BpeTokenizer();
await tok.LoadVocabularyAsync(dir);

Console.WriteLine($"Словник: {tok.VocabSize} токенів; SOT={tok.StartOfTranscriptToken}, EOT={tok.EndOfTextToken}, " +
                  $"transcribe={tok.TranscribeToken}, notimestamps={tok.NoTimestampsToken}, " +
                  $"перший часовий токен={tok.TimestampBeginToken}");
Console.WriteLine($"Мов: {tok.LanguageTokens.Count}; suppress: {tok.SuppressTokens.Count}; " +
                  $"begin_suppress: {tok.BeginSuppressTokens.Count}");
Console.WriteLine("Промпт uk (без міток): " + string.Join(", ", tok.GetInitialPromptTokens("uk", false)));
Console.WriteLine("Промпт uk (з мітками): " + string.Join(", ", tok.GetInitialPromptTokens("uk", true)));

using var doc = JsonDocument.Parse(File.ReadAllText("testdata/reference_tokens.json"));

var ours = new Dictionary<string, int>
{
    ["<|startoftranscript|>"] = tok.StartOfTranscriptToken,
    ["<|endoftext|>"] = tok.EndOfTextToken,
    ["<|transcribe|>"] = tok.TranscribeToken,
    ["<|notimestamps|>"] = tok.NoTimestampsToken,
    ["<|0.00|>"] = tok.TimestampBeginToken,
    ["<|uk|>"] = tok.GetInitialPromptTokens("uk", false)[1],
    ["<|en|>"] = tok.GetInitialPromptTokens("en", false)[1],
};
foreach (var p in doc.RootElement.GetProperty("special").EnumerateObject())
    Console.WriteLine($"{(ours[p.Name] == p.Value.GetInt32() ? "OK  " : "FAIL")} {p.Name}: ours={ours[p.Name]}, ref={p.Value.GetInt32()}");

foreach (var c in doc.RootElement.GetProperty("cases").EnumerateArray())
{
    var text = c.GetProperty("text").GetString()!;
    var ids = c.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32()).ToList();
    var decoded = tok.Decode(ids);
    Console.WriteLine($"{(decoded == text ? "OK  " : "FAIL")} Decode ({ids.Count} токенів): «{decoded}»");
}