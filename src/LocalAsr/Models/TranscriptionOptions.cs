namespace LocalAsr.Models;

/// <summary>Transcription options.</summary>
public sealed class TranscriptionOptions
{
    /// <summary>
    /// ISO 639-1 language code (for example, <c>"uk"</c>, <c>"en"</c>).
    /// If set, language auto-detection is not performed.
    /// Required if <see cref="AutoDetectLanguage"/> is disabled.
    /// </summary>
    public string? Language { get; init; }

    /// <summary>
    /// Automatically detect the language from the first 30-second window of the recording
    /// if <see cref="Language"/> is not set. Enabled by default.
    /// </summary>
    public bool AutoDetectLanguage { get; init; } = true;

    /// <summary>
    /// Return segments with start and end timestamps of phrases.
    /// Disabled by default (the whole window is one segment).
    /// </summary>
    public bool ReturnTimestamps { get; init; }

    /// <summary>
    /// Maximum number of tokens generated for one 30-second window
    /// (1..448). Default is 440.
    /// </summary>
    public int MaxTokens { get; init; } = 440;
}