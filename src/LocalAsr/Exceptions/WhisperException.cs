namespace LocalAsr.Exceptions;

/// <summary>Numeric error codes of the library.</summary>
public enum WhisperErrorCode
{
    /// <summary>Unspecified error.</summary>
    Unknown = 1000,

    /// <summary>File or directory not found.</summary>
    FileNotFound = 1001,

    /// <summary>The model is corrupted or has an unsupported format.</summary>
    InvalidModel = 1002,

    /// <summary>The audio format is not supported or the file could not be decoded.</summary>
    UnsupportedFormat = 1003,

    /// <summary>Model inference failure.</summary>
    InferenceFailed = 1004
}

/// <summary>Base type of all library exceptions.</summary>
public class WhisperException : Exception
{
    /// <summary>Numeric error code.</summary>
    public WhisperErrorCode ErrorCode { get; }

    /// <summary>Creates an exception with a message and an error code.</summary>
    public WhisperException(string message, WhisperErrorCode errorCode = WhisperErrorCode.Unknown,
        Exception? innerException = null)
        : base(message, innerException)
    {
        ErrorCode = errorCode;
    }
}

/// <summary>File or directory not found.</summary>
public sealed class WhisperFileNotFoundException : WhisperException
{
    /// <summary>The path that could not be found.</summary>
    public string? Path { get; }

    /// <summary>Creates an exception for a missing file or directory.</summary>
    public WhisperFileNotFoundException(string message, string? path = null, Exception? innerException = null)
        : base(message, WhisperErrorCode.FileNotFound, innerException)
    {
        Path = path;
    }
}

/// <summary>The model is corrupted, incomplete or not supported.</summary>
public sealed class InvalidModelException : WhisperException
{
    /// <summary>Creates an exception for an invalid model.</summary>
    public InvalidModelException(string message, Exception? innerException = null)
        : base(message, WhisperErrorCode.InvalidModel, innerException) { }
}

/// <summary>The audio format is not supported or the file could not be decoded.</summary>
public sealed class UnsupportedFormatException : WhisperException
{
    /// <summary>Creates an exception for an unsupported format.</summary>
    public UnsupportedFormatException(string message, Exception? innerException = null)
        : base(message, WhisperErrorCode.UnsupportedFormat, innerException) { }
}

/// <summary>Failure of the ONNX model encoder or decoder.</summary>
public sealed class InferenceException : WhisperException
{
    /// <summary>Creates an exception for an inference failure.</summary>
    public InferenceException(string message, Exception? innerException = null)
        : base(message, WhisperErrorCode.InferenceFailed, innerException) { }
}