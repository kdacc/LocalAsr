using System.Diagnostics;
using LocalAsr.Exceptions;
using LocalAsr.Inference;

var dir = args.Length > 0 ? args[0] : "models/whisper-small";

try
{
    var sw = Stopwatch.StartNew();
    using var session = await new ModelLoader().LoadAsync(dir);
    Console.WriteLine($"Модель завантажено за {sw.ElapsedMilliseconds} мс " +
                      $"(hidden={session.HiddenSize}, frames={session.EncoderFrames}, vocab={session.VocabSize})");

    sw.Restart();
    var hidden = await session.RunEncoderAsync(new float[OnnxInferenceSession.MelBins * OnnxInferenceSession.MelFrames]);
    Console.WriteLine($"Енкодер: {hidden.Length} значень за {sw.ElapsedMilliseconds} мс");

    sw.Restart();
    var logits = await session.RunDecoderAsync(new[] { 50258 }, hidden);
    var top = logits.Select((v, i) => (v, i)).OrderByDescending(x => x.v).Take(5);
    Console.WriteLine($"Декодер: {logits.Length} логітів за {sw.ElapsedMilliseconds} мс; топ-5 токенів: " +
                      string.Join(", ", top.Select(x => x.i)));
}
catch (WhisperException ex)
{
    Console.WriteLine($"{ex.GetType().Name} [{ex.ErrorCode}]: {ex.Message}");
}