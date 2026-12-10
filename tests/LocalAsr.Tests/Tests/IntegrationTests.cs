using System.Text.Json;
using LocalAsr.Inference;
using LocalAsr.Models;
using LocalAsr.Tests.Helpers;

namespace LocalAsr.Tests;

[Collection("Model")]
[Trait("Category", "Integration")]
public class IntegrationTests
{
    private static readonly int[] ReferenceTokens =
        { 18977, 2739, 10450, 1827, 740, 5693, 10793, 919, 2344, 32738, 1827, 7853, 3323, 3493, 3605, 30816, 13, 9456, 1635, 50161, 1285, 8008, 1635, 50161, 13, 3422, 16651, 2833, 4203, 9718, 2342, 1784, 5435, 44123, 18425, 16651, 12857, 11, 46647, 5435, 44123, 713, 461, 5150, 11, 4396, 17560, 1675, 13 };

    private static readonly int[] SingleToken = { 1 };
    private readonly ModelFixture _fixture;

    public IntegrationTests(ModelFixture fixture) => _fixture = fixture;

    private string RequireSample(string fileName = "sample.wav")
    {
        Skip.IfNot(_fixture.Available, $"Model not found: {TestPaths.ModelDirectory}");
        var path = TestPaths.TestData(fileName);
        Skip.IfNot(File.Exists(path), $"Missing testdata/{fileName}");
        return path;
    }

    [SkippableFact]
    public async Task Transcribe_SampleWav_ReturnsUkrainianText()
    {
        var path = RequireSample();

        var result = await _fixture.Transcriber!.TranscribeAsync(path);

        Assert.Equal("uk", result.Language);
        Assert.Contains("Микита", result.Text);
        Assert.InRange(result.Duration.TotalSeconds, 9.95, 10.05);
        var segment = Assert.Single(result.Segments);
        Assert.InRange(segment.Confidence, 0.01, 1.0);
    }

    [SkippableFact]
    public void Tokenizer_UnknownLanguage_ThrowsArgumentException()
    {
        Skip.IfNot(_fixture.Available, $"Model not found: {TestPaths.ModelDirectory}");

        Assert.Throws<ArgumentException>(
            () => _fixture.Tokenizer!.GetInitialPromptTokens("xx", false));
    }

    // <|startoftranscript|>, <|uk|>, <|transcribe|> [, <|notimestamps|>]
    private static readonly int[] PromptWithoutTimestamps = { 50258, 50280, 50359, 50363 };
    private static readonly int[] PromptWithTimestamps = { 50258, 50280, 50359 };

    [SkippableFact]
    public void Tokenizer_PromptTokens_MatchWhisperSpecification()
    {
        Skip.IfNot(_fixture.Available, $"Model not found: {TestPaths.ModelDirectory}");
        var tokenizer = _fixture.Tokenizer!;

        Assert.Equal(PromptWithoutTimestamps, tokenizer.GetInitialPromptTokens("uk", false));
        Assert.Equal(PromptWithTimestamps, tokenizer.GetInitialPromptTokens("<|uk|>", true));
    }

    [SkippableFact]
    public async Task Transcribe_WavAndFlac_GiveSameText()
    {
        var wav = RequireSample("sample.wav");
        var flac = RequireSample("sample.flac");

        var a = await _fixture.Transcriber!.TranscribeAsync(wav);
        var b = await _fixture.Transcriber!.TranscribeAsync(flac);

        Assert.Equal(a.Text, b.Text);
    }

    [SkippableFact]
    public async Task Transcribe_FixedLanguage_MatchesAutoDetection()
    {
        var path = RequireSample();

        var auto = await _fixture.Transcriber!.TranscribeAsync(path);
        var fixedLanguage = await _fixture.Transcriber!.TranscribeAsync(path,
            new TranscriptionOptions { AutoDetectLanguage = false, Language = "uk" });

        Assert.Equal(auto.Text, fixedLanguage.Text);
    }
    
    [SkippableFact]
    public async Task Transcribe_LanguageSet_AutoDetectionNotUsed()
    {
        var path = RequireSample();

        var result = await _fixture.Transcriber!.TranscribeAsync(path,
            new TranscriptionOptions { Language = "en" });

        Assert.Equal("en", result.Language);
    }

    [SkippableFact]
    public void Session_MergedDecoder_SupportsCache()
    {
        Skip.IfNot(_fixture.Available, $"Model not found: {TestPaths.ModelDirectory}");

        Assert.True(_fixture.Session!.SupportsDecoderCache);
    }

    [SkippableFact]
    public async Task Transcribe_WithTimestamps_SegmentsAreOrderedAndInsideRecording()
    {
        var path = RequireSample();

        var result = await _fixture.Transcriber!.TranscribeAsync(path,
            new TranscriptionOptions { ReturnTimestamps = true });

        Assert.NotEmpty(result.Segments);
        TimeSpan previousEnd = TimeSpan.Zero;
        foreach (var segment in result.Segments)
        {
            Assert.True(segment.StartTime <= segment.EndTime);
            Assert.True(segment.StartTime >= previousEnd);
            Assert.True(segment.EndTime <= result.Duration + TimeSpan.FromSeconds(0.1));
            previousEnd = segment.EndTime;
        }
    }

    [SkippableFact]
    public async Task Transcribe_CancelledToken_ThrowsOperationCanceled()
    {
        var path = RequireSample();
        using var cts = new CancellationTokenSource();
        cts.Cancel();

        await Assert.ThrowsAnyAsync<OperationCanceledException>(
            () => _fixture.Transcriber!.TranscribeAsync(path, cancellationToken: cts.Token));
    }

    [SkippableFact]
    public async Task Engine_Tokens_MatchHuggingFaceReference()
    {
        var path = RequireSample();
            Skip.IfNot(_fixture.Session!.HiddenSize == 768,
                "Reference tokens were generated for whisper-small");
        var pcm = await _fixture.Audio.LoadAudioAsync(path);
        var mel = _fixture.Audio.GenerateMelSpectrogram(pcm);

        var window = await _fixture.Engine!.RunInferenceAsync(mel,
            new TranscriptionOptions { AutoDetectLanguage = false, Language = "uk" });

        Assert.Equal(ReferenceTokens, window.Tokens);
    }

    [SkippableFact]
    public async Task Engine_DecoderCache_GivesSameTokensAsFullDecoding()
    {
        var path = RequireSample();
            Skip.IfNot(_fixture.Session!.SupportsDecoderCache, "The model does not support KV-cache");

        using var plain = await new ModelLoader(useDecoderCache: false).LoadAsync(TestPaths.ModelDirectory);
        Assert.False(plain.SupportsDecoderCache);
        Assert.Throws<InvalidOperationException>(
                () => plain.RunDecoderCached(SingleToken, new float[1], new DecoderCache()));
        var plainEngine = new TranscriptionEngine(plain, _fixture.Tokenizer!);

        var pcm = await _fixture.Audio.LoadAudioAsync(path);
        var mel = _fixture.Audio.GenerateMelSpectrogram(pcm);

        foreach (var timestamps in new[] { false, true })
        {
            var options = new TranscriptionOptions
            {
                AutoDetectLanguage = false, Language = "uk", ReturnTimestamps = timestamps
            };
            var cached = await _fixture.Engine!.RunInferenceAsync(mel, options);
            var full = await plainEngine.RunInferenceAsync(mel, options);

            Assert.Equal(full.Tokens, cached.Tokens);
        }
    }

    [SkippableFact]
    public void Session_InvalidArguments_Throw()
    {
        Skip.IfNot(_fixture.Available, $"Model not found: {TestPaths.ModelDirectory}");
        var session = _fixture.Session!;

        Assert.Throws<ArgumentException>(() => session.RunEncoder(new float[10]));
        Assert.Throws<ArgumentException>(() => session.RunDecoder(Array.Empty<int>(), new float[1]));
        Assert.Throws<ArgumentException>(
            () => session.RunDecoderCached(Array.Empty<int>(), new float[1], new DecoderCache()));
    }

    [SkippableFact]
    public async Task Engine_NoLanguageAndNoAutoDetect_Throws()
    {
        Skip.IfNot(_fixture.Available, $"Model not found: {TestPaths.ModelDirectory}");
        var mel = new float[OnnxInferenceSession.MelBins * OnnxInferenceSession.MelFrames];
        var options = new TranscriptionOptions { AutoDetectLanguage = false, Language = null };

        await Assert.ThrowsAsync<ArgumentException>(() => _fixture.Engine!.RunInferenceAsync(mel, options));
    }

    [SkippableFact]
    public async Task Transcriber_WithoutDecoderCache_GivesSameText()
    {
        var path = RequireSample();

        using var plain = new OnnxTranscriber(useDecoderCache: false);
        await plain.LoadModelAsync(TestPaths.ModelDirectory);
        Assert.False(plain.UsesDecoderCache);

        var expected = await _fixture.Transcriber!.TranscribeAsync(path);
        var actual = await plain.TranscribeAsync(path);

        Assert.Equal(expected.Text, actual.Text);
    }

    [SkippableFact]
    public void Tokenizer_SpecialTokens_MatchReference()
    {
        var path = RequireSample("reference_tokens.json");
        var tokenizer = _fixture.Tokenizer!;
        using var doc = JsonDocument.Parse(File.ReadAllText(path));
        var special = doc.RootElement.GetProperty("special");

        Assert.Equal(special.GetProperty("<|startoftranscript|>").GetInt32(), tokenizer.StartOfTranscriptToken);
        Assert.Equal(special.GetProperty("<|endoftext|>").GetInt32(), tokenizer.EndOfTextToken);
        Assert.Equal(special.GetProperty("<|transcribe|>").GetInt32(), tokenizer.TranscribeToken);
        Assert.Equal(special.GetProperty("<|notimestamps|>").GetInt32(), tokenizer.NoTimestampsToken);
        Assert.Equal(special.GetProperty("<|0.00|>").GetInt32(), tokenizer.TimestampBeginToken);
        Assert.Equal(special.GetProperty("<|uk|>").GetInt32(), tokenizer.GetInitialPromptTokens("uk", false)[1]);
    }

    [SkippableFact]
    public void Tokenizer_Decode_RestoresTextIncludingMultiByteCharacters()
    {
        var path = RequireSample("reference_tokens.json");
        using var doc = JsonDocument.Parse(File.ReadAllText(path));

        foreach (var testCase in doc.RootElement.GetProperty("cases").EnumerateArray())
        {
            var ids = testCase.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32()).ToList();

            Assert.Equal(testCase.GetProperty("text").GetString(), _fixture.Tokenizer!.Decode(ids));
        }
    }

    [SkippableFact]
    public void Tokenizer_UnknownLanguage_Throws()
    {
        Skip.IfNot(_fixture.Available, "Model not found");

        Assert.Throws<ArgumentException>(() => _fixture.Tokenizer!.GetInitialPromptTokens("xx", false));
    }
}