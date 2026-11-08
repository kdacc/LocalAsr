namespace LocalAsr.Models;

public sealed class TranscriptionSegment
{
    public required string Text { get; init; }
    public required TimeSpan StartTime { get; init; }
    public required TimeSpan EndTime { get; init; }

    public required double Confidence { get; init; }
}