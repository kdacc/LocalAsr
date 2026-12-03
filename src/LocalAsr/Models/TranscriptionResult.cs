namespace LocalAsr.Models;

/// <summary>Результат транскрибації аудіозапису.</summary>
public sealed class TranscriptionResult
{
    /// <summary>Повний розпізнаний текст (сегменти, з'єднані пробілом).</summary>
    public required string Text { get; init; }

    /// <summary>Сегменти тексту з часовими мітками початку й кінця.</summary>
    public required IReadOnlyList<TranscriptionSegment> Segments { get; init; }

    /// <summary>Код мови за ISO 639-1: заданий користувачем або визначений автоматично.</summary>
    public required string Language { get; init; }

    /// <summary>Тривалість аудіозапису.</summary>
    public required TimeSpan Duration { get; init; }
}