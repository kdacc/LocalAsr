# LocalAsr

Кросплатформна бібліотека .NET для локального розпізнавання мовлення за моделями OpenAI Whisper у форматі ONNX. Працює офлайн, без хмарних сервісів.

## Швидкий старт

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

## Модель

Модель не входить у пакет. Експорт у ONNX:

```bash
pip install "optimum-onnx[onnxruntime]"
optimum-cli export onnx --model openai/whisper-small models/whisper-small
```

Підтримуються багатомовні моделі Whisper з 80 Мел-смугами (tiny, base, small, medium).

## Формати аудіо

WAV, MP3, FLAC (будь-яка частота дискретизації та кількість каналів; результат переводиться в mono 16 кГц).
Запис довший за 30 с розбивається на вікна.

## Сторонні компоненти

ONNX Runtime (MIT), NWaves (MIT), NLayer (MIT), CUETools.Codecs.FLAKE-Reloaded (LGPL 2.1,
підключається як окрема незмінена залежність).