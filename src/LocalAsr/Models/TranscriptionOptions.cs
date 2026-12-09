namespace LocalAsr.Models;

/// <summary>Параметри транскрибації.</summary>
public sealed class TranscriptionOptions
{
    /// <summary>
    /// Код мови за ISO 639-1 (наприклад, <c>"uk"</c>, <c>"en"</c>).
    /// Якщо задано, автовизначення мови не виконується.
    /// Обов'язковий, якщо <see cref="AutoDetectLanguage"/> вимкнено.
    /// </summary>
    public string? Language { get; init; }

    /// <summary>
    /// Автоматично визначати мову за першим 30-секундним вікном запису,
    /// якщо <see cref="Language"/> не задано. За замовчуванням увімкнено.
    /// </summary>
    public bool AutoDetectLanguage { get; init; } = true;

    /// <summary>
    /// Повертати сегменти з часовими мітками початку й кінця фрази.
    /// За замовчуванням вимкнено (увесь вміст вікна — один сегмент).
    /// </summary>
    public bool ReturnTimestamps { get; init; }

    /// <summary>
    /// Максимальна кількість токенів, що генеруються для одного 30-секундного вікна
    /// (1..448). За замовчуванням 440.
    /// </summary>
    public int MaxTokens { get; init; } = 440;
}