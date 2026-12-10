namespace LocalAsr.Models;

/// <summary>A fragment of recognized text with timestamps.</summary>
public sealed class TranscriptionSegment
{
    /// <summary>Fragment text.</summary>
    public required string Text { get; init; }

    /// <summary>Fragment start time relative to the beginning of the recording.</summary>
    public required TimeSpan StartTime { get; init; }

    /// <summary>Fragment end time relative to the beginning of the recording.</summary>
    public required TimeSpan EndTime { get; init; }

    /// <summary>
    /// Model confidence from 0 to 1: the mean probability of the selected tokens of the fragment.
    /// </summary>
    public required double Confidence { get; init; }
}