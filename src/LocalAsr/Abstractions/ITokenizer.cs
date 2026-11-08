namespace LocalAsr.Abstractions;

public interface ITokenizer
{
    Task LoadVocabularyAsync(string modelDirectory, CancellationToken cancellationToken = default);

    int[] GetInitialPromptTokens(string? language, bool returnTimestamps);

    string Decode(IReadOnlyList<int> tokens);

    bool IsEndOfText(int token);
}