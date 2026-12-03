namespace LocalAsr.Abstractions;

internal interface IAudioProcessor
{
    Task<float[]> LoadAudioAsync(string filePath, CancellationToken cancellationToken = default);

    float[] ConvertToPcm(float[] interleavedSamples, int sampleRate, int channels);

    float[] GenerateMelSpectrogram(ReadOnlySpan<float> window);
}
