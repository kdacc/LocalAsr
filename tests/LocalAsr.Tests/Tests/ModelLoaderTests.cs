using LocalAsr.Exceptions;
using LocalAsr.Inference;

namespace LocalAsr.Tests;

public class ModelLoaderTests : IDisposable
{
    private static readonly string[] CommonFiles =
        { "encoder_model.onnx", "tokenizer.json", "generation_config.json" };

    private readonly string _dir = Directory.CreateTempSubdirectory("asr-model-").FullName;
    private readonly ModelLoader _loader = new();

    public void Dispose()
    {
        Directory.Delete(_dir, true);
        GC.SuppressFinalize(this);
    }

    private void CreateEmptyFiles(params string[] files)
    {
        foreach (var file in files) File.WriteAllBytes(Path.Combine(_dir, file), Array.Empty<byte>());
    }

    [Fact]
    public void Validate_MissingDirectory_Throws()
    {
        Assert.Throws<WhisperFileNotFoundException>(() => _loader.Validate(Path.Combine(_dir, "nope")));
    }

    [Fact]
    public void Validate_MissingFiles_Throws()
    {
        Assert.Throws<WhisperFileNotFoundException>(() => _loader.Validate(_dir));
    }

    [Fact]
    public void Validate_NoDecoder_Throws()
    {
        CreateEmptyFiles(CommonFiles);

        var ex = Assert.Throws<WhisperFileNotFoundException>(() => _loader.Validate(_dir));
        Assert.Contains("decoder_model_merged.onnx", ex.Message);
    }

    [Fact]
    public void Validate_MergedDecoder_DoesNotThrow()
    {
        CreateEmptyFiles(CommonFiles);
        CreateEmptyFiles("decoder_model_merged.onnx");

        _loader.Validate(_dir);
    }

    [Fact]
    public void Validate_LegacyDecoder_DoesNotThrow()
    {
        CreateEmptyFiles(CommonFiles);
        CreateEmptyFiles("decoder_model.onnx");

        _loader.Validate(_dir);
    }

    [Fact]
    public async Task Load_CorruptedModel_ThrowsInvalidModel()
    {
        CreateEmptyFiles(CommonFiles);
        CreateEmptyFiles("decoder_model_merged.onnx");

        await Assert.ThrowsAsync<InvalidModelException>(() => _loader.LoadAsync(_dir));
    }
}