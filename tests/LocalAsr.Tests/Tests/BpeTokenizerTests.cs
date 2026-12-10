using LocalAsr.Exceptions;
using LocalAsr.Tokenization;

namespace LocalAsr.Tests;

public class BpeTokenizerTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("asr-tokenizer-").FullName;
    private readonly BpeTokenizer _tokenizer = new();

    public void Dispose()
    {
        Directory.Delete(_dir, true);
        GC.SuppressFinalize(this);
    }

    [Fact]
    public async Task LoadVocabulary_MissingFiles_ThrowsFileNotFound()
    {
        await Assert.ThrowsAsync<WhisperFileNotFoundException>(() => _tokenizer.LoadVocabularyAsync(_dir));
    }

    [Fact]
    public async Task LoadVocabulary_UnexpectedFormat_ThrowsInvalidModel()
    {
        await File.WriteAllTextAsync(Path.Combine(_dir, "tokenizer.json"), "{}");
        await File.WriteAllTextAsync(Path.Combine(_dir, "generation_config.json"), "{}");

        await Assert.ThrowsAsync<InvalidModelException>(() => _tokenizer.LoadVocabularyAsync(_dir));
    }
}