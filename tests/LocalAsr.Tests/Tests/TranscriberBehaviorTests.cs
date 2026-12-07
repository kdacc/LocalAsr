using LocalAsr.Models;

namespace LocalAsr.Tests;

public class TranscriberBehaviorTests
{
    [Fact]
    public async Task Transcribe_BeforeLoadModel_ThrowsInvalidOperation()
    {
        using var transcriber = new OnnxTranscriber();

        await Assert.ThrowsAsync<InvalidOperationException>(() => transcriber.TranscribeAsync("any.wav"));
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(0)]
    [InlineData(449)]
    public async Task Transcribe_MaxTokensOutOfRange_Throws(int maxTokens)
    {
        using var transcriber = new OnnxTranscriber();
        var options = new TranscriptionOptions { MaxTokens = maxTokens };

        await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() => transcriber.TranscribeAsync("any.wav", options));
    }

    [Fact]
    public async Task Transcribe_NoLanguageAndNoAutoDetect_Throws()
    {
        using var transcriber = new OnnxTranscriber();
        var options = new TranscriptionOptions { AutoDetectLanguage = false, Language = null };

        await Assert.ThrowsAsync<ArgumentException>(() => transcriber.TranscribeAsync("any.wav", options));
    }

    [Fact]
    public async Task AfterDispose_MethodsThrowObjectDisposed()
    {
        var transcriber = new OnnxTranscriber();
        transcriber.Dispose();

        await Assert.ThrowsAsync<ObjectDisposedException>(() => transcriber.LoadModelAsync("models/x"));
        await Assert.ThrowsAsync<ObjectDisposedException>(() => transcriber.TranscribeAsync("any.wav"));
    }

    [Fact]
    public void Dispose_CalledTwice_DoesNotThrow()
    {
        var transcriber = new OnnxTranscriber();
        transcriber.Dispose();

        var exception = Record.Exception(transcriber.Dispose);

        Assert.Null(exception);
    }

    [Fact]
    public void DefaultOptions_MatchSpecification()
    {
        var options = new TranscriptionOptions();

        Assert.True(options.AutoDetectLanguage);
        Assert.False(options.ReturnTimestamps);
        Assert.Null(options.Language);
        Assert.Equal(440, options.MaxTokens);
    }
    
    [Fact]
    public async Task Transcribe_NoLanguageWhenAutoDetectOff_Throws()
    {
        using var transcriber = new OnnxTranscriber();
        var options = new TranscriptionOptions { AutoDetectLanguage = false };

        await Assert.ThrowsAnyAsync<ArgumentException>(
            () => transcriber.TranscribeAsync("any.wav", options));
    }
}