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
optimum-cli export onnx --model openai/whisper-small \
  --task automatic-speech-recognition-with-past models/whisper-small
```

Каталог моделі має містити `encoder_model.onnx`, `decoder_model_merged.onnx`, `tokenizer.json` і `generation_config.json`. Об'єднаний декодер виконує і перший крок, і кроки з KV-cache однією сесією зі спільними вагами, тому кеш не потребує додаткової пам'яті під другу копію декодера. Старий формат (`decoder_model.onnx + decoder_with_past_model.onnx`) також підтримується. Кеш можна вимкнути через new OnnxTranscriber(useDecoderCache: false).

## Вимірювання швидкодії

```powershell
dotnet build -c Release
powershell -ExecutionPolicy Bypass -File .\tools\measure.ps1              # з KV-cache
powershell -ExecutionPolicy Bypass -File .\tools\measure.ps1 -CompareCache # з кешем і без
```

Скрипт запускає CLI у режимі `--bench`: модель завантажується один раз, кожен файл
транскрибується кілька разів, результати (час завантаження, час транскрибації, RTF,
пікова пам'ять) записуються в `testdata/measure.csv`.

Підтримуються багатомовні моделі Whisper з 80 Мел-смугами (tiny, base, small, medium).

## Формати аудіо

WAV, MP3, FLAC (будь-яка частота дискретизації та кількість каналів; результат переводиться в mono 16 кГц).
Запис довший за 30 с розбивається на вікна.

## Сторонні компоненти

ONNX Runtime (MIT), NWaves (MIT), NLayer (MIT), CUETools.Codecs.FLAKE-Reloaded (LGPL 2.1,
підключається як окрема незмінена залежність).
## Перевірка якості (CI)

`.github/workflows/ci.yml`: експорт моделі в ONNX (кешується), усі тести на Windows, Ubuntu та
macOS (Apple Silicon, ARM64) без пропущених тестів, перевірка CLI, статичний аналіз і покриття в
SonarQube Cloud (секрет `SONAR_TOKEN`), перевірка залежностей на вразливості, збирання NuGet-пакета.
