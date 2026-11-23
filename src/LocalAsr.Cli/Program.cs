using System.Diagnostics;
using LocalAsr;
using LocalAsr.Exceptions;
using LocalAsr.Models;

var positional = args.Where(a => !a.StartsWith("--")).ToArray();
var modelDir = positional.Length > 0 ? positional[0] : "models/whisper-small";
var audioPath = positional.Length > 1 ? positional[1] : "testdata/sample.wav";
bool timestamps = args.Contains("--timestamps");
string? lang = args.SkipWhile(a => a != "--lang").Skip(1).FirstOrDefault();

static string Format(TimeSpan t) => $"{(int)t.TotalMinutes:D2}:{t.Seconds:D2}.{t.Milliseconds / 10:D2}";

using var cts = new CancellationTokenSource();
Console.CancelKeyPress += (_, e) => { e.Cancel = true; cts.Cancel(); };

try
{
    using var transcriber = new OnnxTranscriber();

    var sw = Stopwatch.StartNew();
    await transcriber.LoadModelAsync(modelDir, cts.Token);
    Console.WriteLine($"Модель завантажено за {sw.Elapsed.TotalSeconds:F1} с");

    var options = new TranscriptionOptions
    {
        ReturnTimestamps = timestamps,
        AutoDetectLanguage = lang is null,
        Language = lang
    };

    sw.Restart();
    var result = await transcriber.TranscribeAsync(audioPath, options, cts.Token);

    Console.WriteLine($"Мова: {result.Language}; тривалість запису: {Format(result.Duration)}; " +
                      $"час розпізнавання: {sw.Elapsed.TotalSeconds:F1} с");
    Console.WriteLine($"Текст: {result.Text}");
    foreach (var s in result.Segments)
        Console.WriteLine($"  [{Format(s.StartTime)} --> {Format(s.EndTime)}] ({s.Confidence:F2}) {s.Text}");
}
catch (WhisperException ex)
{
    Console.WriteLine($"{ex.GetType().Name} [{ex.ErrorCode}]: {ex.Message}");
}
catch (OperationCanceledException)
{
    Console.WriteLine("Операцію скасовано користувачем.");
}