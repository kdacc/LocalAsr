using LocalAsr.Abstractions;
using LocalAsr.Exceptions;
using Microsoft.ML.OnnxRuntime;

namespace LocalAsr.Inference;

internal sealed class ModelLoader : IModelLoader
{
    private const string EncoderFile = "encoder_model.onnx";
    private const string DecoderFile = "decoder_model.onnx";
    private const string DecoderWithPastFile = "decoder_with_past_model.onnx";
    private const string MergedDecoderFile = "decoder_model_merged.onnx";

    private static readonly string[] RequiredFiles =
        { EncoderFile, "tokenizer.json", "generation_config.json" };

    private readonly bool _useDecoderCache;

    /// <param name="useDecoderCache">
    /// Використовувати KV-cache декодера. Для об'єднаного декодера (decoder_model_merged.onnx)
    /// кеш доступний завжди; для старого формату потрібен файл decoder_with_past_model.onnx.
    /// </param>
    public ModelLoader(bool useDecoderCache = true) => _useDecoderCache = useDecoderCache;

    public void Validate(string modelDirectory)
    {
        if (!Directory.Exists(modelDirectory))
            throw new WhisperFileNotFoundException($"Каталог моделі не знайдено: {modelDirectory}", modelDirectory);

        foreach (var file in RequiredFiles)
        {
            var path = Path.Combine(modelDirectory, file);
            if (!File.Exists(path))
                throw new WhisperFileNotFoundException($"У каталозі моделі відсутній файл {file}.", path);
        }

        if (!File.Exists(Path.Combine(modelDirectory, MergedDecoderFile)) &&
            !File.Exists(Path.Combine(modelDirectory, DecoderFile)))
            throw new WhisperFileNotFoundException(
                $"У каталозі моделі відсутній файл {MergedDecoderFile} або {DecoderFile}.",
                Path.Combine(modelDirectory, MergedDecoderFile));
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
            InferenceSession? decoderWithPast = null;
            try
            {
                using var options = new SessionOptions { GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL };

                var mergedPath = Path.Combine(modelDirectory, MergedDecoderFile);
                bool merged = File.Exists(mergedPath);
                string decoderFile = merged ? MergedDecoderFile : DecoderFile;

                encoder = new InferenceSession(Path.Combine(modelDirectory, EncoderFile), options);
                decoder = new InferenceSession(Path.Combine(modelDirectory, decoderFile), options);

                var (hidden, frames, vocab) = ReadShapes(encoder, decoder, decoderFile);

                if (merged)
                {
                    Require(decoder.InputMetadata, "use_cache_branch", MergedDecoderFile);
                    return new OnnxInferenceSession(encoder, decoder, hidden, frames, vocab,
                        merged: true, useCache: _useDecoderCache);
                }

                var withPastPath = Path.Combine(modelDirectory, DecoderWithPastFile);
                if (_useDecoderCache && File.Exists(withPastPath))
                {
                    decoderWithPast = new InferenceSession(withPastPath, options);
                    if (!OnnxInferenceSession.IsCacheCompatible(decoder, decoderWithPast))
                    {
                        decoderWithPast.Dispose();
                        decoderWithPast = null;
                    }
                }

                return new OnnxInferenceSession(encoder, decoder, hidden, frames, vocab, decoderWithPast);
            }
            catch (OnnxRuntimeException ex)
            {
                encoder?.Dispose();
                decoder?.Dispose();
                decoderWithPast?.Dispose();
                throw new InvalidModelException("Не вдалося завантажити ONNX-модель.", ex);
            }
            catch
            {
                encoder?.Dispose();
                decoder?.Dispose();
                decoderWithPast?.Dispose();
                throw;
            }
        }, cancellationToken);
    }

    private static (int hidden, int frames, int vocab) ReadShapes(InferenceSession encoder,
        InferenceSession decoder, string decoderFile)
    {
        Require(encoder.InputMetadata, "input_features", EncoderFile);
        Require(encoder.OutputMetadata, "last_hidden_state", EncoderFile);
        Require(decoder.InputMetadata, "input_ids", decoderFile);
        Require(decoder.InputMetadata, "encoder_hidden_states", decoderFile);
        Require(decoder.OutputMetadata, "logits", decoderFile);

        var mel = encoder.InputMetadata["input_features"].Dimensions;
        if (mel.Length != 3 || mel[1] != OnnxInferenceSession.MelBins || mel[2] != OnnxInferenceSession.MelFrames)
            throw new InvalidModelException(
                $"Непідтримувана форма входу енкодера [{string.Join(",", mel)}]; потрібна [-1,{OnnxInferenceSession.MelBins},{OnnxInferenceSession.MelFrames}].");

        var enc = encoder.OutputMetadata["last_hidden_state"].Dimensions;
        var log = decoder.OutputMetadata["logits"].Dimensions;
        if (enc.Length != 3 || enc[1] <= 0 || enc[2] <= 0 || log.Length != 3 || log[2] <= 0)
            throw new InvalidModelException("Непідтримувані форми виходів моделі.");

        return (enc[2], enc[1], log[2]);
    }

    private static void Require(IReadOnlyDictionary<string, NodeMetadata> metadata, string name, string file)
    {
        if (!metadata.ContainsKey(name))
            throw new InvalidModelException($"У файлі {file} відсутній очікуваний вузол «{name}».");
    }
}