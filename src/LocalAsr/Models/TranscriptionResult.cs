namespace LocalAsr.Models;

public sealed class TranscriptionResult
{
    public required string Text { get; init; }

    public required IReadOnlyList<TranscriptionSegment> Segments { get; init; }

    public required string Language { get; init; }

    public required TimeSpan Duration { get; init; }
}