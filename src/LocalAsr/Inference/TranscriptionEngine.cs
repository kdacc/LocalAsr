using LocalAsr.Abstractions;
using LocalAsr.Models;

namespace LocalAsr.Inference;

public sealed record WindowResult(string Language, IReadOnlyList<int> Tokens, double Confidence);

public sealed class TranscriptionEngine
{
    private const int MaxContext = 448;

    private readonly OnnxInferenceSession _session;
    private readonly ITokenizer _tokenizer;

    public TranscriptionEngine(OnnxInferenceSession session, ITokenizer tokenizer)
    {
        _session = session ?? throw new ArgumentNullException(nameof(session));
        _tokenizer = tokenizer ?? throw new ArgumentNullException(nameof(tokenizer));
    }

    public Task<WindowResult> RunInferenceAsync(float[] mel, TranscriptionOptions options,
        CancellationToken cancellationToken = default)
        => Task.Run(() => RunInference(mel, options, cancellationToken), cancellationToken);

    private WindowResult RunInference(float[] mel, TranscriptionOptions options, CancellationToken ct)
    {
        var hidden = _session.RunEncoder(mel);
        ct.ThrowIfCancellationRequested();

        string language = options.AutoDetectLanguage
            ? DetectLanguage(hidden)
            : options.Language ?? throw new ArgumentException("Мову не задано, а автовизначення вимкнено.", nameof(options));

        var prompt = _tokenizer.GetInitialPromptTokens(language, returnTimestamps: false);
        var (tokens, confidence) = GenerateTokens(hidden, prompt, options.MaxTokens, ct);
        return new WindowResult(language, tokens, confidence);
    }

    private string DetectLanguage(float[] hidden)
    {
        var logits = _session.RunDecoder(new[] { _tokenizer.StartOfTranscriptToken }, hidden);

        int best = -1;
        float bestValue = float.NegativeInfinity;
        foreach (var id in _tokenizer.LanguageTokens)
        {
            if (id < logits.Length && logits[id] > bestValue)
            {
                bestValue = logits[id];
                best = id;
            }
        }
        return _tokenizer.GetLanguageCode(best);
    }

    public (List<int> Tokens, double Confidence) GenerateTokens(float[] hidden, int[] prompt, int maxTokens,
        CancellationToken ct = default)
    {
        var sequence = new List<int>(prompt);
        var generated = new List<int>();
        double probabilitySum = 0;

        for (int step = 0; step < maxTokens && sequence.Count < MaxContext; step++)
        {
            ct.ThrowIfCancellationRequested();

            var logits = _session.RunDecoder(sequence, hidden);
            var (token, probability) = SelectNext(logits, isFirstStep: step == 0);

            if (_tokenizer.IsEndOfText(token)) break;

            sequence.Add(token);
            generated.Add(token);
            probabilitySum += probability;
        }

        double confidence = generated.Count == 0 ? 0 : probabilitySum / generated.Count;
        return (generated, confidence);
    }

    private (int Token, double Probability) SelectNext(float[] logits, bool isFirstStep)
    {
        const float NegInf = float.NegativeInfinity;

        foreach (var id in _tokenizer.SuppressTokens)
            if ((uint)id < (uint)logits.Length) logits[id] = NegInf;

        if (isFirstStep)
            foreach (var id in _tokenizer.BeginSuppressTokens)
                if ((uint)id < (uint)logits.Length) logits[id] = NegInf;

        for (int id = _tokenizer.EndOfTextToken + 1; id < logits.Length; id++)
            logits[id] = NegInf;

        int best = -1;
        float max = NegInf;
        for (int i = 0; i < logits.Length; i++)
        {
            if (logits[i] > max) { max = logits[i]; best = i; }
        }

        double sum = 0;
        for (int i = 0; i < logits.Length; i++)
            if (!float.IsNegativeInfinity(logits[i])) sum += Math.Exp(logits[i] - max);

        return (best, 1.0 / sum);
    }
}