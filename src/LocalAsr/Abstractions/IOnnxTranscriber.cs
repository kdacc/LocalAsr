using LocalAsr.Models;

namespace LocalAsr.Abstractions;

/// <summary>
/// Public contract of the library: loading a Whisper model and local
/// (offline) transcription of audio files.
/// </summary>
public interface IOnnxTranscriber : IDisposable
{
    /// <summary>
    /// Loads a Whisper ONNX model (encoder, decoder and vocabulary) from a directory.
    /// A repeated call replaces the previously loaded model.
    /// </summary>
    Task LoadModelAsync(string modelDirectory, CancellationToken cancellationToken = default);

    /// <summary>
    /// Converts an audio recording (WAV, MP3 or FLAC) to text. Recordings longer than 30 s
    /// are processed in consecutive 30-second windows.
    /// </summary>
    Task<TranscriptionResult> TranscribeAsync(string audioFilePath, TranscriptionOptions? options = null,
        CancellationToken cancellationToken = default);
}