using LocalAsr.Exceptions;
using LocalAsr.Inference;

namespace LocalAsr.Tests;

public class ModelLoaderTests : IDisposable
{
    private static readonly string[] RequiredFiles =
        { "encoder_model.onnx", "decoder_model.onnx", "tokenizer.json", "generation_config.json" };

    private readonly string _dir = Directory.CreateTempSubdirectory("asr-model-").FullName;
    private readonly ModelLoader _loader = new();

    public void Dispose()
    {
        Directory.Delete(_dir, true);
        GC.SuppressFinalize(this);
    }

    private void CreateEmptyModelFiles()
    {
        foreach (var file in RequiredFiles) File.WriteAllBytes(Path.Combine(_dir, file), Array.Empty<byte>());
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
    public void Validate_AllFilesPresent_DoesNotThrow()
    {
        CreateEmptyModelFiles();

        _loader.Validate(_dir);
    }

    [Fact]
    public async Task Load_CorruptedModel_ThrowsInvalidModel()
    {
        CreateEmptyModelFiles();

        await Assert.ThrowsAsync<InvalidModelException>(() => _loader.LoadAsync(_dir));
    }
}