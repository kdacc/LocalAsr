using LocalAsr.Exceptions;

namespace LocalAsr.Tests;

public class ExceptionTests
{
    [Fact]
    public void ErrorCodes_MatchSpecification()
    {
        Assert.Equal(1000, (int)WhisperErrorCode.Unknown);
        Assert.Equal(1001, (int)WhisperErrorCode.FileNotFound);
        Assert.Equal(1002, (int)WhisperErrorCode.InvalidModel);
        Assert.Equal(1003, (int)WhisperErrorCode.UnsupportedFormat);
        Assert.Equal(1004, (int)WhisperErrorCode.InferenceFailed);
    }

    [Fact]
    public void FileNotFound_ExposesCodeAndPath()
    {
        var ex = new WhisperFileNotFoundException("Файл не знайдено", "a.wav");
        Assert.Equal(WhisperErrorCode.FileNotFound, ex.ErrorCode);
        Assert.Equal("a.wav", ex.Path);
    }

    [Fact]
    public void InferenceException_KeepsInnerExceptionAndCode()
    {
        var inner = new InvalidOperationException("збій");
        var ex = new InferenceException("Помилка інференсу", inner);
        Assert.Equal(WhisperErrorCode.InferenceFailed, ex.ErrorCode);
        Assert.Same(inner, ex.InnerException);
    }

    [Fact]
    public void AllExceptions_DeriveFromWhisperException()
    {
        Assert.IsAssignableFrom<WhisperException>(new WhisperFileNotFoundException("m"));
        Assert.IsAssignableFrom<WhisperException>(new InvalidModelException("m"));
        Assert.IsAssignableFrom<WhisperException>(new UnsupportedFormatException("m"));
        Assert.IsAssignableFrom<WhisperException>(new InferenceException("m"));
    }
}