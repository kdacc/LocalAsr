using LocalAsr.Exceptions;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace LocalAsr.Inference;

/// <summary>
/// Кеш ключів і значень уваги декодера (KV-cache) для одного 30-секундного вікна.
/// Ключі словника — імена входів past_key_values.* декодера.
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

    /// <summary>Чи використовується KV-cache декодера.</summary>
    public bool SupportsDecoderCache => _useCache;

    /// <summary>
    /// Створює сесію з енкодера та об'єднаного декодера (decoder_model_merged.onnx):
    /// одна сесія декодера виконує і перший крок, і кроки з KV-cache; гілку вибирає вхід use_cache_branch.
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
            // Форма past-тензора: [batch, heads, sequence, head_size].
            var d = decoder.InputMetadata[name].Dimensions;
            if (d.Length != 4 || d[1] <= 0 || d[3] <= 0)
                throw new InvalidModelException($"Непідтримувана форма входу {name}.");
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
            throw new ArgumentException($"Очікується {MelBins * MelFrames} значень, отримано {mel.Length}.", nameof(mel));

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
            throw new InferenceException("Помилка під час роботи енкодера.", ex);
        }
    }

    /// <summary>
    /// Запуск декодера без кешу: на вхід подається вся послідовність токенів.
    /// Повертає логіти останньої позиції.
    /// </summary>
    public float[] RunDecoder(IReadOnlyList<int> tokens, float[] encoderHiddenStates)
    {
        ThrowIfDisposed();
        if (tokens.Count == 0)
            throw new ArgumentException("Список токенів порожній.", nameof(tokens));

        try
        {
            var inputs = new List<NamedOnnxValue> { InputIds(tokens), Hidden(encoderHiddenStates) };
            inputs.AddRange(MergedInputs(false, null));
            using var results = _decoder.Run(inputs, LogitsOutput);
            return LastLogits(results[0].AsTensor<float>(), tokens.Count);
        }
        catch (OnnxRuntimeException ex)
        {
            throw new InferenceException("Помилка під час роботи декодера.", ex);
        }
    }

    /// <summary>
    /// Запуск декодера з KV-cache. Якщо кеш порожній, на вхід подається весь початковий промпт,
    /// і декодер заповнює кеш.
    /// Інакше подається лише останній токен, і декодер дописує в кеш один крок.
    /// Обидва режими виконує одна сесія декодера, режим задає вхід use_cache_branch.
    /// Повертає логіти останньої позиції.
    /// </summary>
    public float[] RunDecoderCached(IReadOnlyList<int> tokens, float[] encoderHiddenStates, DecoderCache cache)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(cache);
        if (!SupportsDecoderCache)
            throw new InvalidOperationException("KV-cache недоступний для цієї моделі.");
        if (tokens.Count == 0)
            throw new ArgumentException("Список токенів порожній.", nameof(tokens));

        try
        {
            // Перший крок: увесь промпт і порожній кеш; наступні: лише останній токен і накопичений кеш.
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
                    // present.X стає входом past_key_values.X на наступному кроці.
                    var tensor = value.AsTensor<float>();
                    cache.Values[PastPrefix + value.Name[PresentPrefix.Length..]] =
                        new DenseTensor<float>(tensor.ToArray(), tensor.Dimensions);
                }
            }
            return logits ?? throw new InferenceException("Декодер не повернув logits.");
        }
        catch (OnnxRuntimeException ex)
        {
            throw new InferenceException("Помилка під час роботи декодера.", ex);
        }
    }

    /// <summary>
    /// Додаткові входи об'єднаного декодера: past_key_values.* та use_cache_branch.
    /// На першому кроці гілка з кешем не виконується, тому past-тензори заповнюються нулями.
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