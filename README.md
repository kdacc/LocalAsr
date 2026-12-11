# LocalAsr

A cross-platform .NET library for offline speech-to-text using OpenAI Whisper models in ONNX format.
Audio is processed locally with ONNX Runtime; no cloud service or Python runtime is required at run time.

## Requirements

- .NET 10 or later
- Windows x64, Linux x64 or macOS on Apple Silicon
- RAM: 8 GB for `whisper-small`, 16 GB for `whisper-medium`

## Installation

Download `LocalAsr.1.0.0.nupkg` from the [Releases](https://github.com/kdacc/LocalAsr/releases) page
into a local folder (for example, `packages`) and add it to your project:

```bash
dotnet add package LocalAsr --source ./packages
```

Alternatively, build the package from source:

```bash
dotnet pack src/LocalAsr/LocalAsr.csproj -c Release -o ./packages
```

## Model

The model is not included in the package. Export a multilingual Whisper model to ONNX once (requires Python):

```bash
pip install "optimum-onnx[onnxruntime]"
optimum-cli export onnx --model openai/whisper-small \
  --task automatic-speech-recognition-with-past models/whisper-small
```

The model directory must contain `encoder_model.onnx`, `decoder_model_merged.onnx`,
`tokenizer.json` and `generation_config.json`. Supported models: `tiny`, `base`, `small`, `medium`.

## Usage

```csharp
using LocalAsr;
using LocalAsr.Models;

using var transcriber = new OnnxTranscriber();
await transcriber.LoadModelAsync("models/whisper-small");

var result = await transcriber.TranscribeAsync("audio.mp3",
    new TranscriptionOptions { Language = "uk", ReturnTimestamps = true });

Console.WriteLine(result.Text);
foreach (var s in result.Segments)
    Console.WriteLine($"[{s.StartTime} - {s.EndTime}] {s.Text}");
```

Supported audio formats: WAV, MP3, FLAC of any length, sample rate and number of channels.
Load the model once and reuse the `OnnxTranscriber` instance for all files.

## Options

| Property | Default | Description |
|---|---|---|
| Language | null | ISO 639-1 code (`"uk"`, `"en"`, ...). If set, auto-detection is skipped. |
| AutoDetectLanguage | true | Detect the language from the first 30 seconds if `Language` is not set. |
| ReturnTimestamps | false | Return segments with start and end times. |
| MaxTokens | 440 | Maximum tokens per 30-second window (1–448). |

`TranscribeAsync` accepts a `CancellationToken`. The KV-cache is enabled by default; it can be
disabled with `new OnnxTranscriber(useDecoderCache: false)`.

## Errors

All library errors derive from `WhisperException` and have an `ErrorCode`:

| Exception | Code | Cause |
|---|---|---|
| WhisperFileNotFoundException | 1001 | Audio file, model directory or model file not found |
| InvalidModelException | 1002 | Model is corrupted or not supported |
| UnsupportedFormatException | 1003 | Audio format not supported or file cannot be decoded |
| InferenceException | 1004 | Model inference failed |

Invalid options throw `ArgumentException`; calling `TranscribeAsync` before `LoadModelAsync`
throws `InvalidOperationException`.
