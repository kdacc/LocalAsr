using LocalAsr.Exceptions;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace LocalAsr.Inference;

/// <summary>
/// Кеш ключів і значень уваги декодера (KV-cache) для одного 30-секундного вікна.
/// Ключі словника — імена входів past_key_values.* моделі decoder_with_past_model.onnx.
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

    private static readonly string[] EncoderOutputs = { "last_hidden_state" };
    private static readonly string[] LogitsOutput = { "logits" };

    private readonly InferenceSession _encoder;
    private readonly InferenceSession _decoder;
    private readonly InferenceSession? _decoderWithPast;

    // Виходи, які запитуються в decoder_model.onnx на першому кроці з кешем: logits + усі present.*.
    private readonly string[] _decoderCacheOutputs = Array.Empty<string>();
    // Входи past_key_values.* та виходи моделі з кешем.
    private readonly string[] _pastInputs = Array.Empty<string>();
    private readonly string[] _withPastOutputs = Array.Empty<string>();
    private readonly bool _withPastNeedsHidden;

    private bool _disposed;

    public int HiddenSize { get; }
    public int EncoderFrames { get; }
    public int VocabSize { get; }

    /// <summary>Чи використовується KV-cache декодера (є сумісний decoder_with_past_model.onnx).</summary>
    public bool SupportsDecoderCache => _decoderWithPast is not null;

    internal OnnxInferenceSession(InferenceSession encoder, InferenceSession decoder,
        int hiddenSize, int encoderFrames, int vocabSize, InferenceSession? decoderWithPast = null)
    {
        _encoder = encoder;
        _decoder = decoder;
        HiddenSize = hiddenSize;
        EncoderFrames = encoderFrames;
        VocabSize = vocabSize;

        if (decoderWithPast is not null)
        {
            _decoderWithPast = decoderWithPast;
            _decoderCacheOutputs = decoder.OutputMetadata.Keys
                .Where(n => n == "logits" || n.StartsWith(PresentPrefix, StringComparison.Ordinal)).ToArray();
            _pastInputs = decoderWithPast.InputMetadata.Keys
                .Where(n => n.StartsWith(PastPrefix, StringComparison.Ordinal)).ToArray();
            // Ключі/значення уваги до енкодера не змінюються між кроками, тому їх не запитуємо
            // (якщо модель їх і повертає) — інакше на кожному кроці копіювалися б великі тензори.
            _withPastOutputs = decoderWithPast.OutputMetadata.Keys
                .Where(n => n == "logits" || (n.StartsWith(PresentPrefix, StringComparison.Ordinal)
                                              && !n.Contains(".encoder.", StringComparison.Ordinal)))
                .ToArray();
            _withPastNeedsHidden = decoderWithPast.InputMetadata.ContainsKey("encoder_hidden_states");
        }
    }

    /// <summary>
    /// Перевіряє, що decoder_with_past_model.onnx можна використати разом із decoder_model.onnx:
    /// кожному входу past_key_values.X відповідає вихід present.X першого декодера,
    /// а інших невідомих входів немає.
    /// </summary>
    internal static bool IsCacheCompatible(InferenceSession decoder, InferenceSession decoderWithPast)
    {
        var inputs = decoderWithPast.InputMetadata.Keys.ToList();
        var outputs = decoderWithPast.OutputMetadata.Keys.ToHashSet(StringComparer.Ordinal);
        var presents = decoder.OutputMetadata.Keys
            .Where(n => n.StartsWith(PresentPrefix, StringComparison.Ordinal))
            .ToHashSet(StringComparer.Ordinal);

        if (!inputs.Contains("input_ids") || !outputs.Contains("logits")) return false;

        var past = inputs.Where(n => n.StartsWith(PastPrefix, StringComparison.Ordinal)).ToList();
        if (past.Count == 0) return false;

        foreach (var name in inputs)
        {
            if (name is "input_ids" or "encoder_hidden_states") continue;
            if (!name.StartsWith(PastPrefix, StringComparison.Ordinal)) return false;
            if (!presents.Contains(PresentPrefix + name[PastPrefix.Length..])) return false;
        }

        // Кожен present.* моделі з кешем має оновлювати один із її входів.
        foreach (var name in outputs.Where(n => n.StartsWith(PresentPrefix, StringComparison.Ordinal)))
            if (!past.Contains(PastPrefix + name[PresentPrefix.Length..])) return false;

        return true;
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
            using var results = _decoder.Run(
                new[] { InputIds(tokens), Hidden(encoderHiddenStates) },
                LogitsOutput);
            return LastLogits(results[0].AsTensor<float>(), tokens.Count);
        }
        catch (OnnxRuntimeException ex)
        {
            throw new InferenceException("Помилка під час роботи декодера.", ex);
        }
    }

    /// <summary>
    /// Запуск декодера з KV-cache. Якщо кеш порожній, на вхід подається весь початковий промпт
    /// і працює decoder_model.onnx, який заповнює кеш (зокрема ключі/значення уваги до енкодера,
    /// що далі не змінюються). Інакше подається лише останній токен і працює
    /// decoder_with_past_model.onnx, який дописує в кеш один крок.
    /// Повертає логіти останньої позиції.
    /// </summary>
    public float[] RunDecoderCached(IReadOnlyList<int> tokens, float[] encoderHiddenStates, DecoderCache cache)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(cache);
        if (_decoderWithPast is null)
            throw new InvalidOperationException("Модель не містить decoder_with_past_model.onnx.");
        if (tokens.Count == 0)
            throw new ArgumentException("Список токенів порожній.", nameof(tokens));

        try
        {
            IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results;
            if (cache.IsEmpty)
            {
                results = _decoder.Run(
                    new[] { InputIds(tokens), Hidden(encoderHiddenStates) },
                    _decoderCacheOutputs);
            }
            else
            {
                var inputs = new List<NamedOnnxValue>(_pastInputs.Length + 2) { InputIds(tokens) };
                if (_withPastNeedsHidden) inputs.Add(Hidden(encoderHiddenStates));
                foreach (var name in _pastInputs)
                    inputs.Add(NamedOnnxValue.CreateFromTensor(name, cache.Values[name]));
                results = _decoderWithPast.Run(inputs, _withPastOutputs);
            }

            using (results)
            {
                float[]? logits = null;
                foreach (var value in results)
                {
                    if (value.Name == "logits")
                    {
                        logits = LastLogits(value.AsTensor<float>(), tokens.Count);
                    }
                    else if (value.Name.StartsWith(PresentPrefix, StringComparison.Ordinal))
                    {
                        // Результати звільняються після Run, тому тензор копіюється в керовану пам'ять.
                        var tensor = value.AsTensor<float>();
                        cache.Values[PastPrefix + value.Name[PresentPrefix.Length..]] =
                            new DenseTensor<float>(tensor.ToArray(), tensor.Dimensions);
                    }
                }
                return logits ?? throw new InferenceException("Декодер не повернув logits.");
            }
        }
        catch (OnnxRuntimeException ex)
        {
            throw new InferenceException("Помилка під час роботи декодера.", ex);
        }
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
        // Модель з кешем повертає логіти лише для поданих токенів, тому беремо останню позицію
        // з фактичної форми тензора.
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
        _decoderWithPast?.Dispose();
    }
}
