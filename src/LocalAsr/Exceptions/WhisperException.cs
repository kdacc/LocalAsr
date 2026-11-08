namespace LocalAsr.Exceptions;

public enum WhisperErrorCode
{
    Unknown = 0,
    FileNotFound = 1,
    InvalidModel = 2,
    UnsupportedFormat = 3,
    InferenceFailed = 4
}

public class WhisperException : Exception
{
    public WhisperErrorCode ErrorCode { get; }

    public WhisperException(string message, WhisperErrorCode errorCode = WhisperErrorCode.Unknown,
        Exception? innerException = null)
        : base(message, innerException)
    {
        ErrorCode = errorCode;
    }
}

public sealed class WhisperFileNotFoundException : WhisperException
{
    public string? Path { get; }

    public WhisperFileNotFoundException(string message, string? path = null, Exception? innerException = null)
        : base(message, WhisperErrorCode.FileNotFound, innerException)
    {
        Path = path;
    }
}

public sealed class InvalidModelException : WhisperException
{
    public InvalidModelException(string message, Exception? innerException = null)
        : base(message, WhisperErrorCode.InvalidModel, innerException) { }
}

public sealed class UnsupportedFormatException : WhisperException
{
    public UnsupportedFormatException(string message, Exception? innerException = null)
        : base(message, WhisperErrorCode.UnsupportedFormat, innerException) { }
}

public sealed class InferenceException : WhisperException
{
    public InferenceException(string message, Exception? innerException = null)
        : base(message, WhisperErrorCode.InferenceFailed, innerException) { }
}