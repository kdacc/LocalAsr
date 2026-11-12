using LocalAsr.Abstractions;
using LocalAsr.Exceptions;
using NLayer;
using NWaves.Audio;
using NWaves.Operations;
using NWaves.Signals;

namespace LocalAsr.Audio;

public sealed class AudioProcessor : IAudioProcessor
{
    public const int TargetSampleRate = 16000;

    public async Task<float[]> LoadAudioAsync(string filePath, CancellationToken cancellationToken = default)
    {
        if (!File.Exists(filePath))
            throw new WhisperFileNotFoundException($"Аудіофайл не знайдено: {filePath}", filePath);

        return await Task.Run(() => Decode(filePath, cancellationToken), cancellationToken);
    }

    private float[] Decode(string path, CancellationToken ct)
    {
        var extension = Path.GetExtension(path).ToLowerInvariant();
        try
        {
            float[] pcm = extension switch
            {
                ".wav" => DecodeWav(path),
                ".mp3" => DecodeMp3(path, ct),
                ".flac" => throw new UnsupportedFormatException("Формат FLAC ще не підтримується."),
                _ => throw new UnsupportedFormatException($"Непідтримуваний формат файлу: «{extension}».")
            };

            if (pcm.Length == 0)
                throw new UnsupportedFormatException("Файл не містить аудіоданих.");

            return Normalize(pcm);
        }
        catch (WhisperException)
        {
            throw;
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            throw new UnsupportedFormatException($"Не вдалося декодувати файл: {Path.GetFileName(path)}.", ex);
        }
    }

    private float[] DecodeWav(string path)
    {
        using var stream = File.OpenRead(path);
        var wave = new WaveFile(stream);
        var signals = wave.Signals;
        int sampleRate = signals[0].SamplingRate;

        var mono = new float[signals[0].Length];
        foreach (var signal in signals)
            for (int i = 0; i < mono.Length; i++)
                mono[i] += signal.Samples[i];
        if (signals.Count > 1)
            for (int i = 0; i < mono.Length; i++)
                mono[i] /= signals.Count;

        return Resample(mono, sampleRate);
    }

    private float[] DecodeMp3(string path, CancellationToken ct)
    {
        using var mpeg = new MpegFile(path);
        var all = new List<float>();
        var buffer = new float[16384];
        int read;
        while ((read = mpeg.ReadSamples(buffer, 0, buffer.Length)) > 0)
        {
            ct.ThrowIfCancellationRequested();
            for (int i = 0; i < read; i++) all.Add(buffer[i]);
        }
        return ConvertToPcm(all.ToArray(), mpeg.SampleRate, mpeg.Channels);
    }

    public float[] ConvertToPcm(float[] interleavedSamples, int sampleRate, int channels)
    {
        if (channels < 1) throw new ArgumentOutOfRangeException(nameof(channels));

        float[] mono;
        if (channels == 1)
        {
            mono = interleavedSamples;
        }
        else
        {
            int frames = interleavedSamples.Length / channels;
            mono = new float[frames];
            for (int i = 0; i < frames; i++)
            {
                float sum = 0;
                for (int c = 0; c < channels; c++) sum += interleavedSamples[i * channels + c];
                mono[i] = sum / channels;
            }
        }
        return Resample(mono, sampleRate);
    }

    private static float[] Resample(float[] mono, int sampleRate)
    {
        if (sampleRate == TargetSampleRate) return mono;
        var signal = new DiscreteSignal(sampleRate, mono);
        return Operation.Resample(signal, TargetSampleRate).Samples;
    }

    internal static float[] Normalize(float[] samples)
    {
        for (int i = 0; i < samples.Length; i++)
        {
            float v = samples[i];
            samples[i] = float.IsNaN(v) ? 0f : Math.Clamp(v, -1f, 1f);
        }
        return samples;
    }

    public float[] GenerateMelSpectrogram(ReadOnlySpan<float> window)
        => throw new NotImplementedException("Мел-спектрограма буде реалізована на фазі 6.");
}