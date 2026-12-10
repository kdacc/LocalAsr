using LocalAsr.Audio;
using LocalAsr.Exceptions;
using LocalAsr.Tests.Helpers;

namespace LocalAsr.Tests;

public class AudioProcessorTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("asr-audio-").FullName;
    private readonly AudioProcessor _processor = new();

    private static readonly float[] AveragedStereo = { 0.5f, 0.5f, 0.5f };

    public void Dispose()
    {
        Directory.Delete(_dir, true);
        GC.SuppressFinalize(this);
    }

    [Fact]
    public async Task LoadAudio_MissingFile_ThrowsFileNotFound()
    {
        await Assert.ThrowsAsync<WhisperFileNotFoundException>(
            () => _processor.LoadAudioAsync(Path.Combine(_dir, "missing.wav")));
    }

    [Fact]
    public async Task LoadAudio_UnsupportedExtension_ThrowsUnsupportedFormat()
    {
        var path = Path.Combine(_dir, "fake.txt");
        await File.WriteAllTextAsync(path, "test");
        await Assert.ThrowsAsync<UnsupportedFormatException>(() => _processor.LoadAudioAsync(path));
    }

    [Fact]
    public async Task LoadAudio_EmptyWav_ThrowsUnsupportedFormat()
    {
        var path = Path.Combine(_dir, "empty.wav");
        WavWriter.Write(path, Array.Empty<short>(), 16000);
        await Assert.ThrowsAsync<UnsupportedFormatException>(() => _processor.LoadAudioAsync(path));
    }

    [Fact]
    public async Task LoadAudio_CorruptedWav_ThrowsUnsupportedFormat()
    {
        var path = Path.Combine(_dir, "corrupted.wav");
        await File.WriteAllBytesAsync(path, new byte[] { 1, 2, 3, 4, 5, 6, 7, 8 });
        var ex = await Assert.ThrowsAsync<UnsupportedFormatException>(() => _processor.LoadAudioAsync(path));
        Assert.NotNull(ex.InnerException);
    }

    [Fact]
    public async Task LoadAudio_Wav16kHz_ReturnsNormalizedSamples()
    {
        var path = Path.Combine(_dir, "ramp.wav");
        var samples = Enumerable.Range(0, 1600).Select(i => (short)(i * 10 - 8000)).ToArray();
        WavWriter.Write(path, samples, 16000);

        var pcm = await _processor.LoadAudioAsync(path);

        Assert.Equal(samples.Length, pcm.Length);
        for (int i = 0; i < samples.Length; i += 100)
            Assert.InRange(pcm[i] - samples[i] / 32768f, -1e-3f, 1e-3f);
    }

    [Fact]
    public async Task LoadAudio_Wav48kHz_ResamplesTo16kHz()
    {
        var path = Path.Combine(_dir, "tone48.wav");
        var samples = Enumerable.Range(0, 4800)
            .Select(i => (short)(10000 * Math.Sin(2 * Math.PI * 440 * i / 48000.0))).ToArray();
        WavWriter.Write(path, samples, 48000);

        var pcm = await _processor.LoadAudioAsync(path);

        Assert.Equal(1600, pcm.Length);
    }

    [Fact]
    public void ConvertToPcm_Stereo_AveragesChannels()
    {
        var mono = _processor.ConvertToPcm(new float[] { 1, 0, 1, 0, 1, 0 }, 16000, 2);

        Assert.Equal(AveragedStereo, mono);
    }

    [Fact]
    public void Normalize_ClampsRangeAndReplacesNaN()
    {
        var result = AudioProcessor.Normalize(new[] { 2f, -3f, float.NaN, 0.25f });

        Assert.Equal(new[] { 1f, -1f, 0f, 0.25f }, result);
    }

    [SkippableFact]
    public async Task LoadAudio_FlacAndWav_AreIdentical()
    {
        var wav = TestPaths.TestData("sample.wav");
        var flac = TestPaths.TestData("sample.flac");
        Skip.IfNot(File.Exists(wav) && File.Exists(flac), "Missing testdata/sample.wav or sample.flac");

        var a = await _processor.LoadAudioAsync(wav);
        var b = await _processor.LoadAudioAsync(flac);

        Assert.Equal(a.Length, b.Length);
        Assert.InRange(a.Zip(b, (x, y) => Math.Abs(x - y)).Max(), 0f, 1e-6f);
    }

    [SkippableFact]
    public async Task LoadAudio_Mp3_HasExpectedDuration()
    {
        var mp3 = TestPaths.TestData("sample.mp3");
        Skip.IfNot(File.Exists(mp3), "Missing testdata/sample.mp3");

        var pcm = await _processor.LoadAudioAsync(mp3);

        Assert.InRange(pcm.Length / 16000.0, 9.9, 10.3);
    }
}