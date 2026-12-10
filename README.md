# LocalAsr

A cross-platform .NET library for local speech recognition with OpenAI Whisper models in ONNX format. It works offline, without cloud services, on Windows, Linux and macOS.

## Quick start

```csharp
using LocalAsr;
using LocalAsr.Models;

using var transcriber = new OnnxTranscriber();
await transcriber.LoadModelAsync("models/whisper-small");

var result = await transcriber.TranscribeAsync("audio.wav",
    new TranscriptionOptions { ReturnTimestamps = true });

Console.WriteLine(result.Text);
foreach (var s in result.Segments)
    Console.WriteLine($"[{s.StartTime} - {s.EndTime}] {s.Text}");
```

## Options

| Property | Default | Description |
|---|---|---|
| `Language` | `null` | ISO 639-1 language code (`"uk"`, `"en"`, ...). If set, auto-detection is not performed. |
| `AutoDetectLanguage` | `true` | Detect the language from the first 30-second window if `Language` is not set. |
| `ReturnTimestamps` | `false` | Split the result into segments with start and end timestamps. |
| `MaxTokens` | `440` | Maximum number of tokens per 30-second window (1..448). |

All library errors derive from `WhisperException` and carry a numeric `ErrorCode`
(1001 file not found, 1002 invalid model, 1003 unsupported audio format, 1004 inference failure).

## Model

The model is not included in the package. Export it to ONNX:

```bash
pip install "optimum-onnx[onnxruntime]"
optimum-cli export onnx --model openai/whisper-small \
  --task automatic-speech-recognition-with-past models/whisper-small
```

The model directory must contain `encoder_model.onnx`, `decoder_model_merged.onnx`, `tokenizer.json`
and `generation_config.json`; other exported files are not used. The merged decoder runs both the
first step and the KV-cache steps in a single session with shared weights, so the decoder is loaded
into memory only once. The cache can be disabled with `new OnnxTranscriber(useDecoderCache: false)`.

Multilingual Whisper models with 80 mel bins are supported (tiny, base, small, medium).
Recommended RAM: 8 GB for `small`, 16 GB for `medium`. On devices with less memory, use `small`
or a `medium` model quantized to INT8 with ONNX Runtime tools; the library works with it without changes.

## Audio formats

WAV, MP3, FLAC (any sample rate and number of channels; audio is converted to 16 kHz mono).
Recordings longer than 30 s are processed in consecutive windows.

## Command-line demo

```bash
dotnet run --project src/LocalAsr.Cli -c Release -- --model models/whisper-small --audio audio.wav
```

Options: `--language uk`, `--timestamps`, `--no-cache`.

## Benchmarks

Windows:

```powershell
dotnet build -c Release
powershell -ExecutionPolicy Bypass -File .\tools\measure.ps1               # with KV-cache
powershell -ExecutionPolicy Bypass -File .\tools\measure.ps1 -CompareCache # with and without cache
```

macOS / Linux:

```bash
./tools/measure.sh
```

The scripts run the CLI in `--bench` mode: the model is loaded once, each file is transcribed
several times, and the results (load time, transcription time, RTF, peak memory) are written to
`testdata/measure.csv`. `tools/run.ps1` / `tools/run.sh` and `tools/wer.py` compute WER and CER
on your own recordings in `testdata/audio` with reference texts in `testdata/ref`.

## Third-party components

ONNX Runtime (MIT), NWaves (MIT), NLayer (MIT), CUETools.Codecs.FLAKE-Reloaded (LGPL 2.1,
referenced as a separate unmodified dependency).

## Quality checks (CI)

`.github/workflows/ci.yml`: ONNX model export (cached), all tests on Windows, Ubuntu and
macOS (Apple Silicon, ARM64) with no skipped tests, CLI check, static analysis and coverage in
SonarQube Cloud (`SONAR_TOKEN` secret), dependency vulnerability check, NuGet package build.

## License

MIT
