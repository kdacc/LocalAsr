namespace LocalAsr.Exceptions;

/// <summary>Числові коди помилок бібліотеки.</summary>
public enum WhisperErrorCode
{
    /// <summary>Невизначена помилка.</summary>
    Unknown = 1000,

    /// <summary>Файл або каталог не знайдено.</summary>
    FileNotFound = 1001,

    /// <summary>Модель пошкоджена або має непідтримуваний формат.</summary>
    InvalidModel = 1002,

    /// <summary>Формат аудіофайлу не підтримується або файл не вдалося декодувати.</summary>
    UnsupportedFormat = 1003,

    /// <summary>Збій під час виконання інференсу моделі.</summary>
    InferenceFailed = 1004
}

/// <summary>Базовий тип усіх виключень бібліотеки.</summary>
public class WhisperException : Exception
{
    /// <summary>Числовий код помилки.</summary>
    public WhisperErrorCode ErrorCode { get; }

    /// <summary>Створює виключення з повідомленням і кодом помилки.</summary>
    public WhisperException(string message, WhisperErrorCode errorCode = WhisperErrorCode.Unknown,
        Exception? innerException = null)
        : base(message, innerException)
    {
        ErrorCode = errorCode;
    }
}

/// <summary>Файл або каталог не знайдено.</summary>
public sealed class WhisperFileNotFoundException : WhisperException
{
    /// <summary>Шлях, який не вдалося знайти.</summary>
    public string? Path { get; }

    /// <summary>Створює виключення для відсутнього файлу чи каталогу.</summary>
    public WhisperFileNotFoundException(string message, string? path = null, Exception? innerException = null)
        : base(message, WhisperErrorCode.FileNotFound, innerException)
    {
        Path = path;
    }
}

/// <summary>Модель пошкоджена, неповна або не підтримується.</summary>
public sealed class InvalidModelException : WhisperException
{
    /// <summary>Створює виключення для некоректної моделі.</summary>
    public InvalidModelException(string message, Exception? innerException = null)
        : base(message, WhisperErrorCode.InvalidModel, innerException) { }
}

/// <summary>Формат аудіофайлу не підтримується або файл не вдалося декодувати.</summary>
public sealed class UnsupportedFormatException : WhisperException
{
    /// <summary>Створює виключення для непідтримуваного формату.</summary>
    public UnsupportedFormatException(string message, Exception? innerException = null)
        : base(message, WhisperErrorCode.UnsupportedFormat, innerException) { }
}

/// <summary>Збій під час роботи енкодера чи декодера ONNX-моделі.</summary>
public sealed class InferenceException : WhisperException
{
    /// <summary>Створює виключення для збою інференсу.</summary>
    public InferenceException(string message, Exception? innerException = null)
        : base(message, WhisperErrorCode.InferenceFailed, innerException) { }
}