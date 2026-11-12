using LocalAsr.Audio;
using LocalAsr.Exceptions;

var path = args.Length > 0 ? args[0] : "testdata/sample.wav";
try
{
    var pcm = await new AudioProcessor().LoadAudioAsync(path);
    double rms = Math.Sqrt(pcm.Select(x => (double)x * x).Average());
    Console.WriteLine($"Відліків: {pcm.Length}, тривалість: {pcm.Length / 16000.0:F2} с, " +
                      $"min={pcm.Min():F3}, max={pcm.Max():F3}, RMS={rms:F4}");
}
catch (WhisperException ex)
{
    Console.WriteLine($"{ex.GetType().Name} [{ex.ErrorCode}]: {ex.Message}");
}