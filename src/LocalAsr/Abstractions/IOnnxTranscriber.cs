using LocalAsr.Models;

namespace LocalAsr.Abstractions;

public interface IOnnxTranscriber : IDisposable
{
    Task LoadModelAsync(string modelDirectory, CancellationToken cancellationToken = default);

    Task<TranscriptionResult> TranscribeAsync(string audioFilePath, TranscriptionOptions? options = null,
        CancellationToken cancellationToken = default);
}