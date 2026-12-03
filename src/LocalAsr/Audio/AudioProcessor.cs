using LocalAsr.Abstractions;
using LocalAsr.Exceptions;
using NLayer;
using NWaves.Audio;
using NWaves.Operations;
using NWaves.Signals;
using Flake = CUETools.Codecs.FLAKE;

namespace LocalAsr.Audio;

internal sealed class AudioProcessor : IAudioProcessor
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
               ".flac" => DecodeFlac(path, ct),
                _ => throw new UnsupportedFormatException($"Формат '{extension}' не підтримується. Підтримуються: WAV, MP3, FLAC.")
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

    private float[] DecodeFlac(string path, CancellationToken ct)
    {
        const int blockSize = 16384;

        using var stream = File.OpenRead(path);
        var reader = new Flake.FlakeReader(path, stream);
        try
        {
            var pcm = reader.PCM;
            int channels = pcm.ChannelCount;
            double scale = Math.Pow(2, pcm.BitsPerSample - 1);

            var buffer = new Flake.AudioBuffer(pcm, blockSize);
            var all = new List<float>();
            int read;
            while ((read = reader.Read(buffer, blockSize)) > 0)
            {
                ct.ThrowIfCancellationRequested();

                var samples = buffer.Samples;
                bool sampleMajor = samples.GetLength(1) == channels;
                for (int i = 0; i < read; i++)
                    for (int c = 0; c < channels; c++)
                        all.Add((float)((sampleMajor ? samples[i, c] : samples[c, i]) / scale));
            }

            return ConvertToPcm(all.ToArray(), pcm.SampleRate, channels);
        }
        finally
        {
            reader.Close();
        }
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
        => Resampler.Resample(mono, sampleRate, TargetSampleRate);

    internal static float[] Normalize(float[] samples)
    {
        for (int i = 0; i < samples.Length; i++)
        {
            float v = samples[i];
            samples[i] = float.IsNaN(v) ? 0f : Math.Clamp(v, -1f, 1f);
        }
        return samples;
    }

    private readonly MelSpectrogramGenerator _melGenerator = new();

    public float[] GenerateMelSpectrogram(ReadOnlySpan<float> window)
        => _melGenerator.Generate(window);
}
