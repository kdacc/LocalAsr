using System.Diagnostics;
using System.Globalization;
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

static List<string> Args(string[] args, string name)
{
    var values = new List<string>();
    for (int i = 0; i < args.Length - 1; i++)
        if (args[i] == name) values.Add(args[i + 1]);
    return values;
}

static string Fmt(TimeSpan t) => t.ToString(@"hh\:mm\:ss\.ff");

static long PeakMemoryMb()
{
    using var process = Process.GetCurrentProcess();
    long peak = process.PeakWorkingSet64;
    if (peak > 0) return peak / (1024 * 1024);

    if (getrusage(0, out var usage) == 0)
        return OperatingSystem.IsMacOS() ? usage.MaxRss / (1024 * 1024) : usage.MaxRss / 1024;
    return 0;
}

[System.Runtime.InteropServices.DllImport("libc")]
static extern int getrusage(int who, out RUsage usage);

var modelDir = Arg(args, "--model");
var audioPaths = Args(args, "--audio");
var language = Arg(args, "--language");
bool timestamps = args.Contains("--timestamps");
bool useCache = !args.Contains("--no-cache");
var benchArg = Arg(args, "--bench");
var csvPath = Arg(args, "--csv");
var outDir = Arg(args, "--out-dir");

if (modelDir is null || audioPaths.Count == 0)
{
    Console.WriteLine("Використання:");
    Console.WriteLine("  LocalAsr.Cli --model <каталог моделі> --audio <аудіофайл> [--language uk] [--timestamps] [--no-cache]");
    Console.WriteLine("Режим вимірювання (модель завантажується один раз):");
    Console.WriteLine("  LocalAsr.Cli --model <каталог> --audio <файл1> [--audio <файл2> ...] --bench <N>");
    Console.WriteLine("               [--language uk] [--no-cache] [--csv results.csv] [--out-dir <каталог для текстів>]");
    return 1;
}

int benchRuns = 0;
if (benchArg is not null && (!int.TryParse(benchArg, out benchRuns) || benchRuns < 1))
{
    Console.WriteLine("[ERROR] ArgumentException");
    Console.WriteLine("Значення --bench має бути цілим числом від 1.");
    Console.WriteLine("Завершення роботи з кодом 1.");
    return 1;
}

using var cts = new CancellationTokenSource();
Console.CancelKeyPress += (_, e) => { e.Cancel = true; cts.Cancel(); };

try
{
    using var transcriber = new OnnxTranscriber(useCache);
    var total = Stopwatch.StartNew();

    Console.Write("> Завантаження моделі... ");
    var sw = Stopwatch.StartNew();
    await transcriber.LoadModelAsync(modelDir, cts.Token);
    double loadSeconds = sw.Elapsed.TotalSeconds;
    Console.WriteLine($"done ({loadSeconds:F1}s) | KV-cache: {(transcriber.UsesDecoderCache ? "увімкнено" : "вимкнено")}");

    var options = new TranscriptionOptions
    {
        ReturnTimestamps = timestamps,
        AutoDetectLanguage = language is null,
        Language = language
    };

    if (benchRuns > 0)
        return await RunBenchmarkAsync(transcriber, modelDir, audioPaths, options, benchRuns, loadSeconds,
            csvPath, outDir, cts.Token);

    var audioPath = audioPaths[0];
    Console.WriteLine("> Транскрибація...");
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

static async Task<int> RunBenchmarkAsync(OnnxTranscriber transcriber, string modelDir, List<string> audioPaths,
    TranscriptionOptions options, int runs, double loadSeconds, string? csvPath, string? outDir,
    CancellationToken ct)
{
    var inv = CultureInfo.InvariantCulture;
    string model = Path.GetFileName(Path.TrimEndingDirectorySeparator(modelDir));
    string cache = transcriber.UsesDecoderCache ? "on" : "off";
    var rows = new List<string> { "model,kv_cache,audio,run,audio_s,transcribe_s,rtf,load_s,peak_mb" };

    if (outDir is not null) Directory.CreateDirectory(outDir);

    Console.WriteLine();
    Console.WriteLine($"{"Аудіо",-24} {"Тривал., с",10} {"Холодний, с",12} {"Середній, с",12} {"RTF",6} {"Пік, МБ",8}");

    foreach (var audio in audioPaths)
    {
        var times = new List<double>();
        double duration = 0;
        for (int run = 1; run <= runs; run++)
        {
            var sw = Stopwatch.StartNew();
            var result = await transcriber.TranscribeAsync(audio, options, ct);
            double seconds = sw.Elapsed.TotalSeconds;
            duration = result.Duration.TotalSeconds;
            times.Add(seconds);

            if (run == 1 && outDir is not null)
                await File.WriteAllTextAsync(
                    Path.Combine(outDir, Path.GetFileNameWithoutExtension(audio) + ".txt"), result.Text, ct);

            rows.Add(string.Join(",", model, cache, Path.GetFileName(audio), run.ToString(inv),
                duration.ToString("F2", inv), seconds.ToString("F2", inv), (seconds / duration).ToString("F3", inv),
                loadSeconds.ToString("F2", inv), PeakMemoryMb().ToString(inv)));
        }

        double mean = runs > 1 ? times.Skip(1).Average() : times[0];
        Console.WriteLine($"{Path.GetFileName(audio),-24} {duration,10:F1} {times[0],12:F1} {mean,12:F1} {mean / duration,6:F2} {PeakMemoryMb(),8}");
    }

    Console.WriteLine();
    Console.WriteLine($"Модель: {model} | KV-cache: {cache} | Завантаження моделі: {loadSeconds:F1}s | Пікова пам'ять процесу: {PeakMemoryMb()} МБ");

    if (csvPath is not null)
    {
        bool append = File.Exists(csvPath);
        await File.AppendAllLinesAsync(csvPath, append ? rows.Skip(1) : rows, ct);
        Console.WriteLine($"Результати дописано у {csvPath}");
    }
    return 0;
}

[System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
struct RUsage
{
    public long UtimeSec, UtimeUsec, StimeSec, StimeUsec; 
    public long MaxRss;                                   
    public long IxRss, IdRss, IsRss, MinFlt, MajFlt, NSwap, InBlock, OuBlock,
        MsgSnd, MsgRcv, NSignals, NVcsw, NIvcsw;
}