using System.Diagnostics;
using System.Text;
using LocalAsr;
using LocalAsr.Exceptions;
using LocalAsr.Models;

Console.OutputEncoding = Encoding.UTF8;

static string? Arg(string[] args, string name)
{
    int i = Array.IndexOf(args, name);
    return i >= 0 && i + 1 < args.Length ? args[i + 1] : null;
}

static string Fmt(TimeSpan t) => t.ToString(@"hh\:mm\:ss\.ff");

var modelDir = Arg(args, "--model");
var audioPath = Arg(args, "--audio");
var language = Arg(args, "--language");
bool timestamps = args.Contains("--timestamps");

if (modelDir is null || audioPath is null)
{
    Console.WriteLine("Використання: LocalAsr.Cli --model <каталог моделі> --audio <аудіофайл> [--language uk] [--timestamps]");
    return 1;
}

using var cts = new CancellationTokenSource();
Console.CancelKeyPress += (_, e) => { e.Cancel = true; cts.Cancel(); };

try
{
    using var transcriber = new OnnxTranscriber();
    var total = Stopwatch.StartNew();

    Console.Write("> Завантаження моделі... ");
    var sw = Stopwatch.StartNew();
    await transcriber.LoadModelAsync(modelDir, cts.Token);
    Console.WriteLine($"done ({sw.Elapsed.TotalSeconds:F1}s)");

    Console.WriteLine("> Транскрибація...");
    var options = new TranscriptionOptions
    {
        ReturnTimestamps = timestamps,
        AutoDetectLanguage = language is null,
        Language = language
    };
    var result = await transcriber.TranscribeAsync(audioPath, options, cts.Token);

    Console.WriteLine();
    if (timestamps)
    {
        Console.WriteLine("====== Сегменти ======");
        foreach (var s in result.Segments)
        {
            Console.WriteLine($"[{Fmt(s.StartTime)} → {Fmt(s.EndTime)}]");
            Console.WriteLine(s.Text);
            Console.WriteLine();
        }
        Console.WriteLine($"Сегментів: {result.Segments.Count} | Час виконання: {total.Elapsed.TotalSeconds:F1}s");
    }
    else
    {
        Console.WriteLine("====== Результат ======");
        Console.WriteLine(result.Text);
        Console.WriteLine();
        Console.WriteLine("====== Готово ======");
        Console.WriteLine($"Час виконання: {total.Elapsed.TotalSeconds:F1}s | Мова: {result.Language} | Тривалість запису: {Fmt(result.Duration)}");
    }
    return 0;
}
catch (WhisperException ex)
{
    Console.WriteLine($"[ERROR] {ex.GetType().Name} (code: {(int)ex.ErrorCode})");
    Console.WriteLine(ex.Message);
    Console.WriteLine("Завершення роботи з кодом 1.");
    return 1;
}
catch (ArgumentException ex)
{
    Console.WriteLine($"[ERROR] {ex.GetType().Name}");
    Console.WriteLine(ex.Message);
    Console.WriteLine("Завершення роботи з кодом 1.");
    return 1;
}
catch (OperationCanceledException)
{
    Console.WriteLine("Операцію скасовано користувачем.");
    return 130;
}