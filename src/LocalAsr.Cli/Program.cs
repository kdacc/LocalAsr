using System.Diagnostics;
using LocalAsr.Audio;
using LocalAsr.Inference;
using LocalAsr.Models;
using LocalAsr.Tokenization;

var dir = args.Length > 0 ? args[0] : "models/whisper-small";
var wav = args.Length > 1 ? args[1] : "testdata/sample.wav";

var sw = Stopwatch.StartNew();
using var session = await new ModelLoader().LoadAsync(dir);
var tokenizer = new BpeTokenizer();
await tokenizer.LoadVocabularyAsync(dir);
var audio = new AudioProcessor();
var engine = new TranscriptionEngine(session, tokenizer);
Console.WriteLine($"Ініціалізація: {sw.ElapsedMilliseconds} мс");

var pcm = await audio.LoadAudioAsync(wav);
if (pcm.Length > MelSpectrogramGenerator.WindowSamples)
    pcm = pcm[..MelSpectrogramGenerator.WindowSamples];
var mel = audio.GenerateMelSpectrogram(pcm);

var variants = new[]
{
    ("автовизначення мови", new TranscriptionOptions { AutoDetectLanguage = true }),
    ("мова задана: uk", new TranscriptionOptions { AutoDetectLanguage = false, Language = "uk" })
};

foreach (var (name, options) in variants)
{
    sw.Restart();
    var result = await engine.RunInferenceAsync(mel, options);
    var elapsed = sw.Elapsed.TotalSeconds;

    var full = tokenizer.GetInitialPromptTokens(result.Language, false)
        .Concat(result.Tokens).Append(tokenizer.EndOfTextToken);

    Console.WriteLine();
    Console.WriteLine($"=== {name} ===");
    Console.WriteLine($"Мова: {result.Language}; токенів: {result.Tokens.Count}; " +
                      $"впевненість: {result.Confidence:F3}; час: {elapsed:F1} с");
    Console.WriteLine($"Текст: {tokenizer.Decode(result.Tokens).Trim()}");
    Console.WriteLine($"Токени: [{string.Join(", ", full)}]");
}