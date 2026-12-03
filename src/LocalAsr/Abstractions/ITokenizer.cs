namespace LocalAsr.Abstractions;

internal interface ITokenizer
{
    Task LoadVocabularyAsync(string modelDirectory, CancellationToken cancellationToken = default);

    int VocabSize { get; }
    int StartOfTranscriptToken { get; }
    int EndOfTextToken { get; }
    int TranscribeToken { get; }
    int NoTimestampsToken { get; }
    int TimestampBeginToken { get; }

    IReadOnlyCollection<int> LanguageTokens { get; }

    IReadOnlyCollection<int> SuppressTokens { get; }

    IReadOnlyCollection<int> BeginSuppressTokens { get; }

    int[] GetInitialPromptTokens(string language, bool returnTimestamps);

    string GetLanguageCode(int token);

    bool IsEndOfText(int token);
    bool IsTimestamp(int token);
    double TimestampToSeconds(int token);

    string Decode(IReadOnlyList<int> tokens);
}
