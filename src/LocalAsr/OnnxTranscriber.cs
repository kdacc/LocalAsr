using LocalAsr.Abstractions;
using LocalAsr.Audio;
using LocalAsr.Inference;
using LocalAsr.Models;
using LocalAsr.Tokenization;

namespace LocalAsr;

/// <summary>
/// Main library class (facade): loads a Whisper model in ONNX format and performs
/// local transcription of WAV, MP3 and FLAC audio files. Call <c>Dispose()</c>
/// to release ONNX Runtime resources.
/// </summary>
public sealed class OnnxTranscriber : IOnnxTranscriber
{
    private const int MaxContext = 448;
    private const int MinTailSamples = MelSpectrogramGenerator.SampleRate / 2;

    // If the recognized speech ends at least this many seconds before the end of the window,
    // the next window starts at that point instead of 30 s later.
    private const double MinGapSeconds = 1.0;
    // Protection against too small steps: a smaller shift is not applied.
    private const double MinAdvanceSeconds = 5.0;

    private readonly IModelLoader _modelLoader;
    private readonly IAudioProcessor _audioProcessor;
    private readonly ITokenizer _tokenizer;

    private OnnxInferenceSession? _session;
    private TranscriptionEngine? _engine;
    private bool _disposed;

    /// <summary>Creates an instance with the default implementations of the internal modules.</summary>
    public OnnxTranscriber() : this(useDecoderCache: true) { }

    /// <summary>
    /// Creates an instance with the default implementations of the internal modules.
    /// </summary>
    /// <param name="useDecoderCache">
    /// Use the decoder KV-cache. The cache significantly speeds up decoding;
    /// without it the whole token sequence is passed to the decoder at every step.
    /// </param>
    public OnnxTranscriber(bool useDecoderCache)
        : this(new ModelLoader(useDecoderCache), new AudioProcessor(), new BpeTokenizer()) { }

    /// <summary>
    /// Whether the loaded model uses the decoder KV-cache. <c>false</c> if the model
    /// is not loaded or the cache is disabled
    /// </summary>
    public bool UsesDecoderCache => _session?.SupportsDecoderCache ?? false;

    internal OnnxTranscriber(IModelLoader modelLoader, IAudioProcessor audioProcessor, ITokenizer tokenizer)
    {
        _modelLoader = modelLoader ?? throw new ArgumentNullException(nameof(modelLoader));
        _audioProcessor = audioProcessor ?? throw new ArgumentNullException(nameof(audioProcessor));
        _tokenizer = tokenizer ?? throw new ArgumentNullException(nameof(tokenizer));
    }

    /// <inheritdoc />
    public async Task LoadModelAsync(string modelDirectory, CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();
        ArgumentException.ThrowIfNullOrWhiteSpace(modelDirectory);

        var session = await _modelLoader.LoadAsync(modelDirectory, cancellationToken);
        try
        {
            await _tokenizer.LoadVocabularyAsync(modelDirectory, cancellationToken);
        }
        catch
        {
            session.Dispose();
            throw;
        }

        _session?.Dispose();
        _session = session;
        _engine = new TranscriptionEngine(session, _tokenizer);
    }

    /// <inheritdoc />
    public async Task<TranscriptionResult> TranscribeAsync(string audioFilePath,
        TranscriptionOptions? options = null, CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();
        ArgumentException.ThrowIfNullOrWhiteSpace(audioFilePath);

        options ??= new TranscriptionOptions();
        if (options.MaxTokens < 1 || options.MaxTokens > MaxContext)
            throw new ArgumentOutOfRangeException(nameof(options), $"MaxTokens must be in the range 1..{MaxContext}.");
        if (!options.AutoDetectLanguage && string.IsNullOrWhiteSpace(options.Language))
            throw new ArgumentException("Language is not set and auto-detection is disabled.", nameof(options));

        var engine = _engine ?? throw new InvalidOperationException(
            "The model is not loaded. Call LoadModelAsync() first.");

        var pcm = await _audioProcessor.LoadAudioAsync(audioFilePath, cancellationToken);
        const double sampleRate = MelSpectrogramGenerator.SampleRate;

        var segments = new List<TranscriptionSegment>();
        string language = options.Language ?? string.Empty;

        // Always decode with timestamps (regardless of options.ReturnTimestamps): this way the model
        // does not skip parts of long speech, and the last timestamp shows where the recognized
        // speech of the window ends.
        var windowOptions = new TranscriptionOptions
        {
            Language = options.Language,
            AutoDetectLanguage = options.AutoDetectLanguage,
            ReturnTimestamps = true,
            MaxTokens = options.MaxTokens
        };

        int offset = 0;
        while (offset < pcm.Length)
        {
            cancellationToken.ThrowIfCancellationRequested();

            int length = Math.Min(MelSpectrogramGenerator.WindowSamples, pcm.Length - offset);
            if (offset > 0 && length < MinTailSamples) break;

            var chunk = new float[length];
            Array.Copy(pcm, offset, chunk, 0, length);
            var mel = _audioProcessor.GenerateMelSpectrogram(chunk);

            var result = await engine.RunInferenceAsync(mel, windowOptions, cancellationToken);

            if (offset == 0)
            {
                language = result.Language;
                windowOptions = new TranscriptionOptions
                {
                    Language = language,
                    AutoDetectLanguage = false,
                    ReturnTimestamps = true,
                    MaxTokens = options.MaxTokens
                };
            }

            double windowStart = offset / sampleRate;
            double windowLength = length / sampleRate;
            var windowSegments = engine.BuildSegments(result, windowStart, windowLength, true);

            // Step to the next window: the whole window (30 s) by default; if the speech
            // ended earlier, up to the end of the last segment so the tail of the window is not lost.
            int advance = length;
            if (length == MelSpectrogramGenerator.WindowSamples && windowSegments.Count > 0)
            {
                double speechEnd = windowSegments[windowSegments.Count - 1].EndTime.TotalSeconds - windowStart;
                if (windowLength - speechEnd >= MinGapSeconds && speechEnd >= MinAdvanceSeconds)
                    advance = (int)(speechEnd * sampleRate);
            }

            if (options.ReturnTimestamps)
                segments.AddRange(windowSegments);
            else if (windowSegments.Count > 0)
                segments.Add(MergeWindow(windowSegments, windowStart, (offset + advance) / sampleRate));

            offset += advance;
        }

        return new TranscriptionResult
        {
            Text = string.Join(" ", segments.Select(s => s.Text)),
            Segments = segments,
            Language = language,
            Duration = TimeSpan.FromSeconds(pcm.Length / sampleRate)
        };
    }

    private static TranscriptionSegment MergeWindow(IReadOnlyList<TranscriptionSegment> parts,
        double start, double end) => new()
    {
        Text = string.Join(" ", parts.Select(p => p.Text)),
        StartTime = TimeSpan.FromSeconds(start),
        EndTime = TimeSpan.FromSeconds(end),
        Confidence = parts.Average(p => p.Confidence)
    };

    private void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(_disposed, this);

    /// <summary>
    /// Releases ONNX Runtime resources. Repeated calls are safe; after disposal other methods
    /// throw <see cref="ObjectDisposedException"/>.
    /// </summary>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _session?.Dispose();
        _session = null;
        _engine = null;
    }
}