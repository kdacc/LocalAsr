using LocalAsr.Audio;

namespace LocalAsr.Tests;

public class ResamplerTests
{
    private static float[] Sine(double frequency, int sampleRate, double seconds) =>
        Enumerable.Range(0, (int)(sampleRate * seconds))
            .Select(i => (float)Math.Sin(2 * Math.PI * frequency * i / sampleRate)).ToArray();

    private static double Rms(float[] samples, int from, int to) =>
        Math.Sqrt(samples.Skip(from).Take(to - from).Select(x => (double)x * x).Average());

    [Fact]
    public void NonPositiveRate_Throws()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => Resampler.Resample(new float[1], 0, 16000));
    }

    [Fact]
    public void SameRate_ReturnsInput()
    {
        var input = Sine(440, 16000, 0.1);

        Assert.Same(input, Resampler.Resample(input, 16000, 16000));
    }

    [Theory]
    [InlineData(48000)]
    [InlineData(44100)]
    [InlineData(8000)]
    public void OneSecond_GivesSixteenThousandSamples(int inputRate)
    {
        var output = Resampler.Resample(Sine(440, inputRate, 1.0), inputRate, 16000);

        Assert.Equal(16000, output.Length);
    }

    [Fact]
    public void Tone_KeepsFrequencyAndAmplitude()
    {
        var output = Resampler.Resample(Sine(1000, 48000, 1.0), 48000, 16000);

        Assert.InRange(Rms(output, 500, 15500), 0.69, 0.72);

        int crossings = 0;
        for (int i = 1001; i < 15000; i++)
            if (output[i - 1] < 0 && output[i] >= 0) crossings++;
        Assert.InRange(crossings, 860, 880);
    }

    [Fact]
    public void ToneAboveNewNyquist_IsSuppressed()
    {
        var output = Resampler.Resample(Sine(20000, 48000, 1.0), 48000, 16000);

        Assert.True(Rms(output, 500, 15500) < 0.01);
    }
}