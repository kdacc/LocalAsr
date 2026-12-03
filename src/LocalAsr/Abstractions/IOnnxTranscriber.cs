using LocalAsr.Models;

namespace LocalAsr.Abstractions;

/// <summary>
/// Публічний контракт бібліотеки: завантаження моделі Whisper та локальна
/// (без доступу до мережі) транскрибація аудіофайлів.
/// </summary>
public interface IOnnxTranscriber : IDisposable
{
    /// <summary>
    /// Завантажує ONNX-модель Whisper (енкодер, декодер і словник) із каталогу.
    /// Повторний виклик замінює раніше завантажену модель.
    /// </summary>
    Task LoadModelAsync(string modelDirectory, CancellationToken cancellationToken = default);

    /// <summary>
    /// Перетворює аудіозапис (WAV, MP3 або FLAC) на текст. Запис довший за 30 с
    /// обробляється послідовними вікнами по 30 с.
    /// </summary>
    Task<TranscriptionResult> TranscribeAsync(string audioFilePath, TranscriptionOptions? options = null,
        CancellationToken cancellationToken = default);
}