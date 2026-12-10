using System.Diagnostics;
using System.Globalization;
using System.Text;
using LocalAsr;
using LocalAsr.Exceptions;
using LocalAsr.Models;

Console.OutputEncoding = Encoding.UTF8;
CultureInfo.DefaultThreadCurrentCulture = CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;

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
    using var process = System.Diagnostics.Process.GetCurrentProcess();
    return process.PeakWorkingSet64 / (1024 * 1024);
}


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
    Console.WriteLine("Usage:");
    Console.WriteLine("  LocalAsr.Cli --model <model dir> --audio <audio file> [--language uk] [--timestamps] [--no-cache]");
    Console.WriteLine("Benchmark mode (the model is loaded once):");
    Console.WriteLine("  LocalAsr.Cli --model <dir> --audio <file1> [--audio <file2> ...] --bench <N>");
    Console.WriteLine("               [--language uk] [--no-cache] [--csv results.csv] [--out-dir <output dir>]");
    return 1;
}

int benchRuns = 0;
if (benchArg is not null && (!int.TryParse(benchArg, out benchRuns) || benchRuns < 1))
{
    Console.WriteLine("[ERROR] ArgumentException");
    Console.WriteLine("The --bench value must be an integer greater than or equal to 1.");
    Console.WriteLine("Exited with code 1.");
    return 1;
}

using var cts = new CancellationTokenSource();
Console.CancelKeyPress += (_, e) => { e.Cancel = true; cts.Cancel(); };

try
{
    using var transcriber = new OnnxTranscriber(useCache);
    var total = Stopwatch.StartNew();

    Console.Write("> Loading model... ");
    var sw = Stopwatch.StartNew();
    await transcriber.LoadModelAsync(modelDir, cts.Token);
    double loadSeconds = sw.Elapsed.TotalSeconds;
    Console.WriteLine($"done ({loadSeconds:F1}s) | KV-cache: {(transcriber.UsesDecoderCache ? "enabled" : "disabled")}");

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
    Console.WriteLine("> Transcribing...");
    var result = await transcriber.TranscribeAsync(audioPath, options, cts.Token);

    Console.WriteLine();
    if (timestamps)
    {
        Console.WriteLine("====== Segments ======");
        foreach (var s in result.Segments)
        {
            Console.WriteLine($"[{Fmt(s.StartTime)} → {Fmt(s.EndTime)}]");
            Console.WriteLine(s.Text);
            Console.WriteLine();
        }
        Console.WriteLine($"Segments: {result.Segments.Count} | Elapsed: {total.Elapsed.TotalSeconds:F1}s");
    }
    else
    {
        Console.WriteLine("====== Result ======");
        Console.WriteLine(result.Text);
        Console.WriteLine();
        Console.WriteLine("====== Done ======");
        Console.WriteLine($"Elapsed: {total.Elapsed.TotalSeconds:F1}s | Language: {result.Language} | Duration: {Fmt(result.Duration)}");
    }
    return 0;
}
catch (WhisperException ex)
{
    Console.WriteLine($"[ERROR] {ex.GetType().Name} (code: {(int)ex.ErrorCode})");
    Console.WriteLine(ex.Message);
    Console.WriteLine("Exited with code 1.");
    return 1;
}
catch (ArgumentException ex)
{
    Console.WriteLine($"[ERROR] {ex.GetType().Name}");
    Console.WriteLine(ex.Message);
    Console.WriteLine("Exited with code 1.");
    return 1;
}
catch (OperationCanceledException)
{
    Console.WriteLine("Operation cancelled by user.");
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
    Console.WriteLine($"{"Audio",-24} {"Duration, s",11} {"Cold, s",9} {"Mean, s",9} {"RTF",6} {"Peak, MB",9}");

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
        Console.WriteLine($"{Path.GetFileName(audio),-24} {duration,11:F1} {times[0],9:F1} {mean,9:F1} {mean / duration,6:F2} {PeakMemoryMb(),9}");
    }

    Console.WriteLine();
    Console.WriteLine($"Model: {model} | KV-cache: {cache} | Model load: {loadSeconds:F1}s | Peak process memory: {PeakMemoryMb()} MB");

    if (csvPath is not null)
    {
        bool append = File.Exists(csvPath);
        await File.AppendAllLinesAsync(csvPath, append ? rows.Skip(1) : rows, ct);
        Console.WriteLine($"Results appended to {csvPath}");
    }
    return 0;
}
