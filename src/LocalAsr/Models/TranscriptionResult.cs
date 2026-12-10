namespace LocalAsr.Models;

/// <summary>Result of audio transcription.</summary>
public sealed class TranscriptionResult
{
    /// <summary>Full recognized text (segments joined with a space).</summary>
    public required string Text { get; init; }

    /// <summary>Text segments with start and end timestamps.</summary>
    public required IReadOnlyList<TranscriptionSegment> Segments { get; init; }

    /// <summary>ISO 639-1 language code: set by the user or detected automatically.</summary>
    public required string Language { get; init; }

    /// <summary>Duration of the audio recording.</summary>
    public required TimeSpan Duration { get; init; }
}