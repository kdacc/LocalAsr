using LocalAsr.Exceptions;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace LocalAsr.Inference;

internal sealed class OnnxInferenceSession : IDisposable
{
    public const int MelBins = 80;
    public const int MelFrames = 3000;

    private readonly InferenceSession _encoder;
    private readonly InferenceSession _decoder;
    private bool _disposed;

    public int HiddenSize { get; }
    public int EncoderFrames { get; }
    public int VocabSize { get; }

    internal OnnxInferenceSession(InferenceSession encoder, InferenceSession decoder,
        int hiddenSize, int encoderFrames, int vocabSize)
    {
        _encoder = encoder;
        _decoder = decoder;
        HiddenSize = hiddenSize;
        EncoderFrames = encoderFrames;
        VocabSize = vocabSize;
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
                new[] { "last_hidden_state" });
            return results.First().AsTensor<float>().ToArray();
        }
        catch (OnnxRuntimeException ex)
        {
            throw new InferenceException("Помилка під час роботи енкодера.", ex);
        }
    }

    public float[] RunDecoder(IReadOnlyList<int> tokens, float[] encoderHiddenStates)
    {
        ThrowIfDisposed();
        if (tokens.Count == 0)
            throw new ArgumentException("Список токенів порожній.", nameof(tokens));

        try
        {
            var ids = new long[tokens.Count];
            for (int i = 0; i < ids.Length; i++) ids[i] = tokens[i];

            var idTensor = new DenseTensor<long>(ids, new[] { 1, ids.Length });
            var hidden = new DenseTensor<float>(encoderHiddenStates, new[] { 1, EncoderFrames, HiddenSize });

            using var results = _decoder.Run(
                new[]
                {
                    NamedOnnxValue.CreateFromTensor("input_ids", idTensor),
                    NamedOnnxValue.CreateFromTensor("encoder_hidden_states", hidden)
                },
                new[] { "logits" });

            var logits = results.First().AsTensor<float>();
            int offset = (ids.Length - 1) * VocabSize;
            var last = new float[VocabSize];

            if (logits is DenseTensor<float> dense)
                dense.Buffer.Span.Slice(offset, VocabSize).CopyTo(last);
            else
                for (int i = 0; i < VocabSize; i++) last[i] = logits.GetValue(offset + i);

            return last;
        }
        catch (OnnxRuntimeException ex)
        {
            throw new InferenceException("Помилка під час роботи декодера.", ex);
        }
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
