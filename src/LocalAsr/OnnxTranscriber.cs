using LocalAsr.Abstractions;
using LocalAsr.Audio;
using LocalAsr.Inference;
using LocalAsr.Models;
using LocalAsr.Tokenization;

namespace LocalAsr;

/// <summary>
/// Головний клас бібліотеки (фасад): завантажує модель Whisper у форматі ONNX і виконує
/// локальну транскрибацію аудіофайлів WAV, MP3 та FLAC. Потребує виклику <c>Dispose()</c>
/// для звільнення ресурсів ONNX Runtime.
/// </summary>
public sealed class OnnxTranscriber : IOnnxTranscriber
{
    private const int MaxContext = 448;
    private const int MinTailSamples = MelSpectrogramGenerator.SampleRate / 2;

    // Якщо розпізнане мовлення закінчилось раніше кінця вікна щонайменше на стільки секунд,
    // наступне вікно починається з цього місця, а не через 30 с.
    private const double MinGapSeconds = 1.0;
    // Захист від надто малих кроків: менший зсув не застосовується.
    private const double MinAdvanceSeconds = 5.0;

    private readonly IModelLoader _modelLoader;
    private readonly IAudioProcessor _audioProcessor;
    private readonly ITokenizer _tokenizer;

    private OnnxInferenceSession? _session;
    private TranscriptionEngine? _engine;
    private bool _disposed;

    /// <summary>Створює екземпляр зі стандартними реалізаціями внутрішніх модулів.</summary>
    public OnnxTranscriber() : this(useDecoderCache: true) { }

    /// <summary>
    /// Створює екземпляр зі стандартними реалізаціями внутрішніх модулів.
    /// </summary>
    /// <param name="useDecoderCache">
    /// Використовувати KV-cache декодера, якщо в каталозі моделі є файл decoder_with_past_model.onnx.
    /// Кеш суттєво пришвидшує декодування, але потребує більше оперативної пам'яті
    /// (у пам'ять завантажується ще одна копія декодера).
    /// </param>
    public OnnxTranscriber(bool useDecoderCache)
        : this(new ModelLoader(useDecoderCache), new AudioProcessor(), new BpeTokenizer()) { }

    /// <summary>
    /// Чи використовує завантажена модель KV-cache декодера. Дорівнює <c>false</c>, якщо модель
    /// не завантажена, кеш вимкнено або в каталозі моделі немає сумісного decoder_with_past_model.onnx.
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
            throw new ArgumentOutOfRangeException(nameof(options), $"MaxTokens має бути в межах 1..{MaxContext}.");
        if (!options.AutoDetectLanguage && string.IsNullOrWhiteSpace(options.Language))
            throw new ArgumentException("Мову не задано, а автовизначення вимкнено.", nameof(options));

        var engine = _engine ?? throw new InvalidOperationException(
            "Модель не завантажено. Спочатку викличте LoadModelAsync().");

        var pcm = await _audioProcessor.LoadAudioAsync(audioFilePath, cancellationToken);
        const double sampleRate = MelSpectrogramGenerator.SampleRate;

        var segments = new List<TranscriptionSegment>();
        string language = options.Language ?? string.Empty;

        // Завжди декодуємо з мітками часу (незалежно від options.ReturnTimestamps): так модель
        // не пропускає фрагменти довгого мовлення, а остання мітка показує, де закінчилось
        // розпізнане мовлення вікна.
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

            // Крок до наступного вікна: за замовчуванням усе вікно (30 с); якщо мовлення
            // закінчилось раніше — до кінця останнього сегмента, щоб не губити хвіст вікна.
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
    /// Звільняє ресурси ONNX Runtime. Повторний виклик безпечний; після нього інші методи
    /// кидають <see cref="ObjectDisposedException"/>.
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