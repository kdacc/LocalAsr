using LocalAsr.Abstractions;
using LocalAsr.Exceptions;
using Microsoft.ML.OnnxRuntime;

namespace LocalAsr.Inference;

internal sealed class ModelLoader : IModelLoader
{
    private const string EncoderFile = "encoder_model.onnx";
    private const string DecoderFile = "decoder_model_merged.onnx";

    private static readonly string[] RequiredFiles =
        { EncoderFile, DecoderFile, "tokenizer.json", "generation_config.json" };

    private readonly bool _useDecoderCache;

    /// <param name="useDecoderCache">Use the decoder KV-cache.</param>
    public ModelLoader(bool useDecoderCache = true) => _useDecoderCache = useDecoderCache;

    public void Validate(string modelDirectory)
    {
        if (!Directory.Exists(modelDirectory))
            throw new WhisperFileNotFoundException($"Model directory not found: {modelDirectory}", modelDirectory);

        foreach (var file in RequiredFiles)
        {
            var path = Path.Combine(modelDirectory, file);
            if (!File.Exists(path))
                throw new WhisperFileNotFoundException($"The model directory does not contain the file {file}.", path);
        }
    }

    public async Task<OnnxInferenceSession> LoadAsync(string modelDirectory,
        CancellationToken cancellationToken = default)
    {
        Validate(modelDirectory);
        cancellationToken.ThrowIfCancellationRequested();

        return await Task.Run(() =>
        {
            InferenceSession? encoder = null;
            InferenceSession? decoder = null;
            try
            {
                using var options = new SessionOptions { GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL };

                encoder = new InferenceSession(Path.Combine(modelDirectory, EncoderFile), options);
                decoder = new InferenceSession(Path.Combine(modelDirectory, DecoderFile), options);

                var (hidden, frames, vocab) = ReadShapes(encoder, decoder);
                return new OnnxInferenceSession(encoder, decoder, hidden, frames, vocab, _useDecoderCache);
            }
            catch (OnnxRuntimeException ex)
            {
                encoder?.Dispose();
                decoder?.Dispose();
                throw new InvalidModelException("Failed to load the ONNX model.", ex);
            }
            catch
            {
                encoder?.Dispose();
                decoder?.Dispose();
                throw;
            }
        }, cancellationToken);
    }

    /// <summary>
    /// Checks that the model has the required inputs and outputs and returns
    /// the hidden state size, the number of encoder frames and the vocabulary size.
    /// </summary>
    private static (int hidden, int frames, int vocab) ReadShapes(InferenceSession encoder,
        InferenceSession decoder)
    {
        Require(encoder.InputMetadata, "input_features", EncoderFile);
        Require(encoder.OutputMetadata, "last_hidden_state", EncoderFile);
        Require(decoder.InputMetadata, "input_ids", DecoderFile);
        Require(decoder.InputMetadata, "encoder_hidden_states", DecoderFile);
        Require(decoder.InputMetadata, "use_cache_branch", DecoderFile);
        Require(decoder.OutputMetadata, "logits", DecoderFile);

        var mel = encoder.InputMetadata["input_features"].Dimensions;
        if (mel.Length != 3 || mel[1] != OnnxInferenceSession.MelBins || mel[2] != OnnxInferenceSession.MelFrames)
            throw new InvalidModelException(
                $"Unsupported encoder input shape [{string.Join(",", mel)}]; expected [-1,{OnnxInferenceSession.MelBins},{OnnxInferenceSession.MelFrames}].");

        var enc = encoder.OutputMetadata["last_hidden_state"].Dimensions;
        var log = decoder.OutputMetadata["logits"].Dimensions;
        if (enc.Length != 3 || enc[1] <= 0 || enc[2] <= 0 || log.Length != 3 || log[2] <= 0)
            throw new InvalidModelException("Unsupported model output shapes.");

        return (enc[2], enc[1], log[2]);
    }

    private static void Require(IReadOnlyDictionary<string, NodeMetadata> metadata, string name, string file)
    {
        if (!metadata.ContainsKey(name))
            throw new InvalidModelException($"The file {file} does not contain the expected node '{name}'.");
    }
}