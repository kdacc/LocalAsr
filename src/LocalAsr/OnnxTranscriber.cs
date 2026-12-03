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

    private readonly IModelLoader _modelLoader;
    private readonly IAudioProcessor _audioProcessor;
    private readonly ITokenizer _tokenizer;

    private OnnxInferenceSession? _session;
    private TranscriptionEngine? _engine;
    private bool _disposed;

    /// <summary>Створює екземпляр зі стандартними реалізаціями внутрішніх модулів.</summary>
    public OnnxTranscriber() : this(new ModelLoader(), new AudioProcessor(), new BpeTokenizer()) { }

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
        var windowOptions = options;

        for (int offset = 0; offset < pcm.Length; offset += MelSpectrogramGenerator.WindowSamples)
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
                    ReturnTimestamps = options.ReturnTimestamps,
                    MaxTokens = options.MaxTokens
                };
            }

            segments.AddRange(engine.BuildSegments(result, offset / sampleRate, length / sampleRate,
                options.ReturnTimestamps));
        }

        return new TranscriptionResult
        {
            Text = string.Join(" ", segments.Select(s => s.Text)),
            Segments = segments,
            Language = language,
            Duration = TimeSpan.FromSeconds(pcm.Length / sampleRate)
        };
    }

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