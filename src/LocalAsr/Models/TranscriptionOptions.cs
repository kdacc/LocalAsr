namespace LocalAsr.Models;

public sealed class TranscriptionOptions
{
    public string? Language { get; init; }

    public bool AutoDetectLanguage { get; init; } = true;

    public bool ReturnTimestamps { get; init; } = false;

    public int MaxTokens { get; init; } = 224;
}