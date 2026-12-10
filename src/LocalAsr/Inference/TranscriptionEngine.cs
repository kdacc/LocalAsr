using LocalAsr.Abstractions;
using LocalAsr.Models;

namespace LocalAsr.Inference;

internal sealed record WindowResult(string Language, IReadOnlyList<int> Tokens, IReadOnlyList<double> Probabilities);

internal sealed class TranscriptionEngine
{
    private const int MaxContext = 448;
    private const int MaxInitialTimestampIndex = 50;
    private const float NegInf = float.NegativeInfinity;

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

        // An explicitly set language takes priority: auto-detection runs only if Language is not set.
        bool hasLanguage = !string.IsNullOrWhiteSpace(options.Language);
        string language;
        if (hasLanguage)
            language = options.Language!;
        else if (options.AutoDetectLanguage)
            language = DetectLanguage(hidden);
        else
            throw new ArgumentException("Language is not set and auto-detection is disabled.", nameof(options));

        var prompt = _tokenizer.GetInitialPromptTokens(language, options.ReturnTimestamps);
        var (tokens, probabilities) = GenerateTokens(hidden, prompt, options.MaxTokens, options.ReturnTimestamps, ct);
        return new WindowResult(language, tokens, probabilities);
    }

    private string DetectLanguage(float[] hidden)
    {
        var logits = _session.RunDecoder(new[] { _tokenizer.StartOfTranscriptToken }, hidden);

        int best = -1;
        float bestValue = NegInf;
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

    public (List<int> Tokens, List<double> Probabilities) GenerateTokens(float[] hidden, int[] prompt,
        int maxTokens, bool timestamps, CancellationToken ct = default)
    {
        var sequence = new List<int>(prompt);
        var generated = new List<int>();
        var probabilities = new List<double>();

        var cache = _session.SupportsDecoderCache ? new DecoderCache() : null;

        for (int step = 0; step < maxTokens && sequence.Count < MaxContext; step++)
        {
            ct.ThrowIfCancellationRequested();

            var logits = cache is null
                ? _session.RunDecoder(sequence, hidden)
                : _session.RunDecoderCached(cache.IsEmpty ? sequence : (IReadOnlyList<int>)new[] { sequence[^1] }, hidden, cache);
            var (token, probability) = SelectNext(logits, sequence, prompt.Length, timestamps);

            if (_tokenizer.IsEndOfText(token)) break;

            sequence.Add(token);
            generated.Add(token);
            probabilities.Add(probability);
        }
        return (generated, probabilities);
    }

    private (int Token, double Probability) SelectNext(float[] logits, List<int> sequence, int promptLength,
        bool timestamps)
    {
        int eot = _tokenizer.EndOfTextToken;
        int tsBegin = _tokenizer.TimestampBeginToken;
        bool isFirstStep = sequence.Count == promptLength;

        foreach (var id in _tokenizer.SuppressTokens)
            if ((uint)id < (uint)logits.Length) logits[id] = NegInf;
        if (isFirstStep)
            foreach (var id in _tokenizer.BeginSuppressTokens)
                if ((uint)id < (uint)logits.Length) logits[id] = NegInf;

        Fill(logits, eot + 1, tsBegin, NegInf);

        if (!timestamps)
            Fill(logits, tsBegin, logits.Length, NegInf);
        else
            ApplyTimestampRules(logits, sequence, promptLength, isFirstStep);

        int best = -1;
        float max = NegInf;
        for (int i = 0; i < logits.Length; i++)
            if (logits[i] > max) { max = logits[i]; best = i; }

        if (best < 0) return (eot, 0);

        double sum = 0;
        for (int i = 0; i < logits.Length; i++)
            if (!float.IsNegativeInfinity(logits[i])) sum += Math.Exp(logits[i] - max);

        return (best, 1.0 / sum);
    }

    private void ApplyTimestampRules(float[] logits, List<int> sequence, int promptLength, bool isFirstStep)
    {
        int eot = _tokenizer.EndOfTextToken;
        int tsBegin = _tokenizer.TimestampBeginToken;
        int vocab = logits.Length;

        int generatedCount = sequence.Count - promptLength;
        bool lastWasTimestamp = generatedCount >= 1 && sequence[^1] >= tsBegin;
        bool penultimateWasTimestamp = generatedCount < 2 || sequence[^2] >= tsBegin;

        if (lastWasTimestamp)
        {
            if (penultimateWasTimestamp) Fill(logits, tsBegin, vocab, NegInf); 
            else Fill(logits, 0, eot, NegInf);                                  
        }

        int lastTimestamp = -1;
        for (int i = promptLength; i < sequence.Count; i++)
            if (sequence[i] >= tsBegin) lastTimestamp = sequence[i];
        if (lastTimestamp >= 0)
        {
            int floor = lastWasTimestamp && !penultimateWasTimestamp ? lastTimestamp : lastTimestamp + 1;
            Fill(logits, tsBegin, Math.Min(floor, vocab), NegInf);
        }

        if (isFirstStep)
        {
            Fill(logits, 0, tsBegin, NegInf);
            Fill(logits, Math.Min(tsBegin + MaxInitialTimestampIndex + 1, vocab), vocab, NegInf);
        }

        double timestampMass = LogSumExp(logits, tsBegin, vocab);
        float bestText = NegInf;
        for (int i = 0; i < tsBegin; i++) bestText = Math.Max(bestText, logits[i]);
        if (timestampMass > bestText) Fill(logits, 0, tsBegin, NegInf);
    }

    /// <summary>Converts window tokens to timed segments (windowStart offset in seconds).</summary>
    public IReadOnlyList<TranscriptionSegment> BuildSegments(WindowResult window, double windowStart,
        double windowDuration, bool timestamps)
    {
        var segments = new List<TranscriptionSegment>();

        if (!timestamps)
        {
            var text = _tokenizer.Decode(window.Tokens).Trim();
            if (text.Length > 0)
                segments.Add(Create(text, windowStart, windowStart + windowDuration, window.Probabilities));
            return segments;
        }

        var textTokens = new List<int>();
        var textProbabilities = new List<double>();
        double? start = null;

        void Emit(double end)
        {
            var text = _tokenizer.Decode(textTokens).Trim();
            double from = start ?? 0;
            if (text.Length > 0 && from < windowDuration)
                segments.Add(Create(text, windowStart + from, windowStart + Math.Max(from, end), textProbabilities));
            textTokens.Clear();
            textProbabilities.Clear();
            start = null;
        }

        for (int i = 0; i < window.Tokens.Count; i++)
        {
            int token = window.Tokens[i];
            if (_tokenizer.IsTimestamp(token))
            {
                double time = Math.Min(_tokenizer.TimestampToSeconds(token), windowDuration);
                if (textTokens.Count == 0) start = time;
                else Emit(time);
            }
            else
            {
                textTokens.Add(token);
                textProbabilities.Add(window.Probabilities[i]);
            }
        }
        if (textTokens.Count > 0) Emit(windowDuration);
        return segments;
    }

    private static TranscriptionSegment Create(string text, double start, double end,
        IReadOnlyList<double> probabilities) => new()
    {
        Text = text,
        StartTime = TimeSpan.FromSeconds(start),
        EndTime = TimeSpan.FromSeconds(end),
        Confidence = probabilities.Count == 0 ? 0 : probabilities.Average()
    };

    private static void Fill(float[] array, int from, int to, float value)
    {
        for (int i = Math.Max(0, from); i < Math.Min(to, array.Length); i++) array[i] = value;
    }

    private static double LogSumExp(float[] values, int from, int to)
    {
        float max = NegInf;
        for (int i = from; i < to; i++) max = Math.Max(max, values[i]);
        if (float.IsNegativeInfinity(max)) return NegInf;

        double sum = 0;
        for (int i = from; i < to; i++)
            if (!float.IsNegativeInfinity(values[i])) sum += Math.Exp(values[i] - max);
        return max + Math.Log(sum);
    }
}