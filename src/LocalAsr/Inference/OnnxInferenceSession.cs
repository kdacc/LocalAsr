using LocalAsr.Exceptions;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace LocalAsr.Inference;

/// <summary>
/// Decoder attention key/value cache (KV-cache) for one 30-second window.
/// Dictionary keys are the names of the decoder's past_key_values.* inputs.
/// </summary>
internal sealed class DecoderCache
{
    internal Dictionary<string, DenseTensor<float>> Values { get; } = new(StringComparer.Ordinal);

    public bool IsEmpty => Values.Count == 0;
}

internal sealed class OnnxInferenceSession : IDisposable
{
    public const int MelBins = 80;
    public const int MelFrames = 3000;

    private const string PastPrefix = "past_key_values.";
    private const string PresentPrefix = "present.";
    private const string UseCacheBranch = "use_cache_branch";

    private static readonly string[] EncoderOutputs = { "last_hidden_state" };
    private static readonly string[] LogitsOutput = { "logits" };

    private readonly InferenceSession _encoder;
    private readonly InferenceSession _decoder;
    private readonly string[] _decoderCacheOutputs;
    private readonly string[] _pastInputs;
    private readonly string[] _withPastOutputs;

    private readonly bool _useCache;
    private readonly Dictionary<string, int[]> _dummyPastShapes = new(StringComparer.Ordinal);

    private bool _disposed;

    public int HiddenSize { get; }
    public int EncoderFrames { get; }
    public int VocabSize { get; }

    /// <summary>Whether the decoder KV-cache is used.</summary>
    public bool SupportsDecoderCache => _useCache;

    /// <summary>
    /// Creates a session from the encoder and the merged decoder (decoder_model_merged.onnx):
    /// a single decoder session runs both the first step and the KV-cache steps; the branch is selected by the use_cache_branch input.
    /// </summary>
    internal OnnxInferenceSession(InferenceSession encoder, InferenceSession decoder,
        int hiddenSize, int encoderFrames, int vocabSize, bool useCache)
    {
        _encoder = encoder;
        _decoder = decoder;
        HiddenSize = hiddenSize;
        EncoderFrames = encoderFrames;
        VocabSize = vocabSize;
        _useCache = useCache;

        _pastInputs = decoder.InputMetadata.Keys
            .Where(n => n.StartsWith(PastPrefix, StringComparison.Ordinal)).ToArray();
        foreach (var name in _pastInputs)
        {
            // Past tensor shape: [batch, heads, sequence, head_size].
            var d = decoder.InputMetadata[name].Dimensions;
            if (d.Length != 4 || d[1] <= 0 || d[3] <= 0)
                throw new InvalidModelException($"Unsupported shape of input {name}.");
            _dummyPastShapes[name] = new[] { 1, d[1], 1, d[3] };
        }

        _decoderCacheOutputs = decoder.OutputMetadata.Keys
            .Where(n => n == "logits" || n.StartsWith(PresentPrefix, StringComparison.Ordinal)).ToArray();
        _withPastOutputs = decoder.OutputMetadata.Keys
            .Where(n => n == "logits" || (n.StartsWith(PresentPrefix, StringComparison.Ordinal)
                                          && !n.Contains(".encoder.", StringComparison.Ordinal)))
            .ToArray();
    }

    public float[] RunEncoder(float[] mel)
    {
        ThrowIfDisposed();
        if (mel.Length != MelBins * MelFrames)
            throw new ArgumentException($"Expected {MelBins * MelFrames} values, got {mel.Length}.", nameof(mel));

        try
        {
            var input = new DenseTensor<float>(mel, new[] { 1, MelBins, MelFrames });
            using var results = _encoder.Run(
                new[] { NamedOnnxValue.CreateFromTensor("input_features", input) },
                EncoderOutputs);
            return results[0].AsTensor<float>().ToArray();
        }
        catch (OnnxRuntimeException ex)
        {
            throw new InferenceException("Encoder inference failed.", ex);
        }
    }

    /// <summary>
    /// Runs the decoder without cache: the whole token sequence is passed as input.
    /// Returns the logits of the last position.
    /// </summary>
    public float[] RunDecoder(IReadOnlyList<int> tokens, float[] encoderHiddenStates)
    {
        ThrowIfDisposed();
        if (tokens.Count == 0)
            throw new ArgumentException("The token list is empty.", nameof(tokens));

        try
        {
            var inputs = new List<NamedOnnxValue> { InputIds(tokens), Hidden(encoderHiddenStates) };
            inputs.AddRange(MergedInputs(false, null));
            using var results = _decoder.Run(inputs, LogitsOutput);
            return LastLogits(results[0].AsTensor<float>(), tokens.Count);
        }
        catch (OnnxRuntimeException ex)
        {
            throw new InferenceException("Decoder inference failed.", ex);
        }
    }

    /// <summary>
    /// Runs the decoder with KV-cache. If the cache is empty, the whole initial prompt is passed
    /// and the decoder fills the cache.
    /// Otherwise only the last token is passed, and the decoder appends one step to the cache.
    /// Both modes are run by a single decoder session; the mode is set by the use_cache_branch input.
    /// Returns the logits of the last position.
    /// </summary>
    public float[] RunDecoderCached(IReadOnlyList<int> tokens, float[] encoderHiddenStates, DecoderCache cache)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(cache);
        if (!SupportsDecoderCache)
            throw new InvalidOperationException("KV-cache is not available for this model.");
        if (tokens.Count == 0)
            throw new ArgumentException("The token list is empty.", nameof(tokens));

        try
        {
            // First step: the whole prompt and an empty cache; next steps: only the last token and the accumulated cache.
            bool useCache = !cache.IsEmpty;
            var inputs = new List<NamedOnnxValue> { InputIds(tokens), Hidden(encoderHiddenStates) };
            inputs.AddRange(MergedInputs(useCache, cache));
            using var results = _decoder.Run(inputs, useCache ? _withPastOutputs : _decoderCacheOutputs);

            float[]? logits = null;
            foreach (var value in results)
            {
                if (value.Name == "logits")
                {
                    logits = LastLogits(value.AsTensor<float>(), tokens.Count);
                }
                else if (value.Name.StartsWith(PresentPrefix, StringComparison.Ordinal))
                {
                    // present.X becomes the past_key_values.X input on the next step.
                    var tensor = value.AsTensor<float>();
                    cache.Values[PastPrefix + value.Name[PresentPrefix.Length..]] =
                        new DenseTensor<float>(tensor.ToArray(), tensor.Dimensions);
                }
            }
            return logits ?? throw new InferenceException("The decoder did not return logits.");
        }
        catch (OnnxRuntimeException ex)
        {
            throw new InferenceException("Decoder inference failed.", ex);
        }
    }

    /// <summary>
    /// Extra inputs of the merged decoder: past_key_values.* and use_cache_branch.
    /// On the first step the cache branch is not executed, so the past tensors are filled with zeros.
    /// </summary>
    private IEnumerable<NamedOnnxValue> MergedInputs(bool useCache, DecoderCache? cache)
    {
        foreach (var name in _pastInputs)
        {
            var tensor = useCache ? cache!.Values[name] : new DenseTensor<float>(_dummyPastShapes[name]);
            yield return NamedOnnxValue.CreateFromTensor(name, tensor);
        }
        yield return NamedOnnxValue.CreateFromTensor(UseCacheBranch,
            new DenseTensor<bool>(new[] { useCache }, new[] { 1 }));
    }

    private static NamedOnnxValue InputIds(IReadOnlyList<int> tokens)
    {
        var ids = new long[tokens.Count];
        for (int i = 0; i < ids.Length; i++) ids[i] = tokens[i];
        return NamedOnnxValue.CreateFromTensor("input_ids", new DenseTensor<long>(ids, new[] { 1, ids.Length }));
    }

    private NamedOnnxValue Hidden(float[] encoderHiddenStates) =>
        NamedOnnxValue.CreateFromTensor("encoder_hidden_states",
            new DenseTensor<float>(encoderHiddenStates, new[] { 1, EncoderFrames, HiddenSize }));

    private float[] LastLogits(Tensor<float> logits, int sequenceLength)
    {
        int positions = logits.Dimensions.Length == 3 ? logits.Dimensions[1] : sequenceLength;
        int offset = (positions - 1) * VocabSize;
        var last = new float[VocabSize];

        if (logits is DenseTensor<float> dense)
            dense.Buffer.Span.Slice(offset, VocabSize).CopyTo(last);
        else
            for (int i = 0; i < VocabSize; i++) last[i] = logits.GetValue(offset + i);

        return last;
    }

    public Task<float[]> RunEncoderAsync(float[] mel, CancellationToken cancellationToken = default)
        => Task.Run(() => RunEncoder(mel), cancellationToken);

    public Task<float[]> RunDecoderAsync(IReadOnlyList<int> tokens, float[] encoderHiddenStates,
        CancellationToken cancellationToken = default)
        => Task.Run(() => RunDecoder(tokens, encoderHiddenStates), cancellationToken);

    private void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(_disposed, this);

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _encoder.Dispose();
        _decoder.Dispose();
    }
}