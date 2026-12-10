using LocalAsr.Audio;
using LocalAsr.Tests.Helpers;

namespace LocalAsr.Tests;

public class MelSpectrogramGeneratorTests
{
    private readonly MelSpectrogramGenerator _generator = new();

    [Fact]
    public void Generate_ReturnsEightyByThreeThousandValues()
    {
        var mel = _generator.Generate(new float[16000]);

        Assert.Equal(MelSpectrogramGenerator.MelBins * MelSpectrogramGenerator.Frames, mel.Length);
    }

    [Fact]
    public void Generate_Silence_GivesConstantFloor()
    {
        var mel = _generator.Generate(new float[8000]);

        Assert.All(mel, value => Assert.Equal(-1.5f, value, 3)); 
    }

    [Fact]
    public void Generate_WindowLongerThan30Seconds_Throws()
    {
        Assert.Throws<ArgumentException>(
            () => _generator.Generate(new float[MelSpectrogramGenerator.WindowSamples + 1]));
    }

    [Fact]
    public void Generate_1kHzTone_PeaksInExpectedMelBand()
    {
        var tone = Enumerable.Range(0, 16000)
            .Select(i => (float)Math.Sin(2 * Math.PI * 1000 * i / 16000.0)).ToArray();

        var mel = _generator.Generate(tone);

        int bestBand = Enumerable.Range(0, MelSpectrogramGenerator.MelBins)
            .MaxBy(m => Enumerable.Range(10, 80).Average(t => mel[m * MelSpectrogramGenerator.Frames + t]));
        Assert.InRange(bestBand, 22, 31);
    }

    [SkippableFact]
    public void FilterBank_MatchesHuggingFaceReference()
    {
        var path = TestPaths.TestData("reference_filters.npy");
        Skip.IfNot(File.Exists(path), "Missing testdata/reference_filters.npy");

        var reference = NpyReader.LoadFloats(path);
        var ours = _generator.GetFilterBankCopy();

        double max = 0;
        for (int m = 0; m < 80; m++)
            for (int k = 0; k < 201; k++)
                max = Math.Max(max, Math.Abs(ours[m * 201 + k] - reference[k * 80 + m]));
        Assert.True(max < 1e-6, $"max|Δ| = {max}");
    }

    [SkippableFact]
    public void MelSpectrogram_MatchesHuggingFaceReference()
    {
        var audioPath = TestPaths.TestData("reference_audio.npy");
        var melPath = TestPaths.TestData("reference_mel.npy");
        Skip.IfNot(File.Exists(audioPath) && File.Exists(melPath), "Missing reference files in testdata");

        var mel = _generator.Generate(NpyReader.LoadFloats(audioPath));
        var reference = NpyReader.LoadFloats(melPath);

        Assert.Equal(reference.Length, mel.Length);
        double max = mel.Zip(reference, (a, b) => Math.Abs(a - b)).Max();
        Assert.True(max < 1e-4, $"max|Δ| = {max}");
    }
}