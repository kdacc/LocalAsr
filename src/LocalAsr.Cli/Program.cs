using System.Diagnostics;
using System.Text;
using LocalAsr.Audio;

static float[] LoadNpy(string path)
{
    var bytes = File.ReadAllBytes(path);
    int major = bytes[6];
    int headerStart = major == 1 ? 10 : 12;
    int headerLen = major == 1 ? BitConverter.ToUInt16(bytes, 8) : (int)BitConverter.ToUInt32(bytes, 8);
    var header = Encoding.ASCII.GetString(bytes, headerStart, headerLen);
    if (header.Contains("'fortran_order': True")) throw new NotSupportedException(header);
    bool f8 = header.Contains("<f8");
    if (!f8 && !header.Contains("<f4")) throw new NotSupportedException(header);

    int size = f8 ? 8 : 4, dataStart = headerStart + headerLen;
    var result = new float[(bytes.Length - dataStart) / size];
    for (int i = 0; i < result.Length; i++)
        result[i] = f8 ? (float)BitConverter.ToDouble(bytes, dataStart + i * size)
                       : BitConverter.ToSingle(bytes, dataStart + i * size);
    return result;
}

static void Compare(string title, float[] a, float[] b)
{
    if (a.Length != b.Length) { Console.WriteLine($"{title}: різна довжина {a.Length} і {b.Length}"); return; }
    double max = 0, sum = 0;
    for (int i = 0; i < a.Length; i++)
    {
        double d = Math.Abs(a[i] - b[i]);
        max = Math.Max(max, d);
        sum += d;
    }
    Console.WriteLine($"{title}: max|Δ| = {max:E2}, середнє|Δ| = {sum / a.Length:E2}");
}

var wav = args.Length > 0 ? args[0] : "testdata/sample.wav";
var gen = new MelSpectrogramGenerator();


var ours = gen.GetFilterBankCopy();
var refFilters = LoadNpy("testdata/reference_filters.npy");
var refTransposed = new float[ours.Length];
for (int m = 0; m < 80; m++)
    for (int k = 0; k < 201; k++)
        refTransposed[m * 201 + k] = refFilters[k * 80 + m];
Compare("Фільтри", ours, refTransposed);


var refAudio = LoadNpy("testdata/reference_audio.npy");
var refMel = LoadNpy("testdata/reference_mel.npy");
var sw = Stopwatch.StartNew();
var mel = gen.Generate(refAudio);
Console.WriteLine($"Мел-спектрограма: {mel.Length} значень за {sw.ElapsedMilliseconds} мс");
Compare("Алгоритм (еталонне аудіо)", mel, refMel);


var pcm = await new AudioProcessor().LoadAudioAsync(wav);
var melE2E = gen.Generate(pcm);
Compare("Наскрізно (наше аудіо)", melE2E, refMel);

// --- діагностика наскрізної розбіжності ---
int sr = BitConverter.ToInt32(File.ReadAllBytes(wav), 24);
Console.WriteLine($"Частота дискретизації WAV: {sr} Гц");
Compare("PCM (наше vs librosa)", pcm, refAudio);

for (int lag = -3; lag <= 3; lag++)
{
    double sum = 0; int count = 0;
    for (int i = 10; i < pcm.Length - 10; i++)
    {
        sum += Math.Abs(pcm[i + lag] - refAudio[i]);
        count++;
    }
    Console.WriteLine($"  зсув {lag,2}: середнє|Δ| = {sum / count:E2}");
}

foreach (int m in new[] { 0, 20, 40, 60, 70, 79 })
{
    double sum = 0;
    for (int t = 0; t < 600; t++) sum += Math.Abs(melE2E[m * 3000 + t] - refMel[m * 3000 + t]);
    Console.WriteLine($"  Мел-смуга {m,2}: середнє|Δ| (перші 600 кадрів) = {sum / 600:E2}");
}