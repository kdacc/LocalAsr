using LocalAsr.Audio;
using LocalAsr.Inference;
using LocalAsr.Tests.Helpers;
using LocalAsr.Tokenization;

namespace LocalAsr.Tests;

public sealed class ModelFixture : IAsyncLifetime
{
    public bool Available { get; private set; }
    public OnnxTranscriber? Transcriber { get; private set; }
    internal OnnxInferenceSession? Session { get; private set; }
    internal BpeTokenizer? Tokenizer { get; private set; }
    internal TranscriptionEngine? Engine { get; private set; }
    internal AudioProcessor Audio { get; } = new();

    /// <summary>Чи містить каталог моделі об'єднаний декодер (decoder_model_merged.onnx).</summary>
    public bool IsMerged { get; private set; }

    public async Task InitializeAsync()
    {
        var dir = TestPaths.ModelDirectory;
        IsMerged = File.Exists(Path.Combine(dir, "decoder_model_merged.onnx"));
        Available = File.Exists(Path.Combine(dir, "encoder_model.onnx")) &&
                    (IsMerged || File.Exists(Path.Combine(dir, "decoder_model.onnx")));
        if (!Available) return;

        Transcriber = new OnnxTranscriber();
        await Transcriber.LoadModelAsync(dir);

        Session = await new ModelLoader().LoadAsync(dir);
        Tokenizer = new BpeTokenizer();
        await Tokenizer.LoadVocabularyAsync(dir);
        Engine = new TranscriptionEngine(Session, Tokenizer);
    }

    public Task DisposeAsync()
    {
        Transcriber?.Dispose();
        Session?.Dispose();
        return Task.CompletedTask;
    }
}

[CollectionDefinition("Model")]
public class ModelCollection : ICollectionFixture<ModelFixture> { }