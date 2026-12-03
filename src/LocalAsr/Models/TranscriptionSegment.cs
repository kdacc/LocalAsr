namespace LocalAsr.Models;

/// <summary>Фрагмент розпізнаного тексту з часовими мітками.</summary>
public sealed class TranscriptionSegment
{
    /// <summary>Текст фрагмента.</summary>
    public required string Text { get; init; }

    /// <summary>Час початку фрагмента відносно початку запису.</summary>
    public required TimeSpan StartTime { get; init; }

    /// <summary>Час закінчення фрагмента відносно початку запису.</summary>
    public required TimeSpan EndTime { get; init; }

    /// <summary>
    /// Оцінка впевненості моделі від 0 до 1: середня ймовірність обраних токенів фрагмента.
    /// </summary>
    public required double Confidence { get; init; }
}