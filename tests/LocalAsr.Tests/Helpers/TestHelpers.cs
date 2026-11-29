using System.Text;

namespace LocalAsr.Tests.Helpers;

internal static class TestPaths
{
    private static readonly Lazy<string> Root = new(FindRoot);

    public static string RepoRoot => Root.Value;

    public static string TestData(string fileName) => Path.Combine(RepoRoot, "testdata", fileName);

    public static string ModelDirectory =>
        Environment.GetEnvironmentVariable("ASR_MODEL_DIR") ?? Path.Combine(RepoRoot, "models", "whisper-small");

    private static string FindRoot()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "LocalAsr.slnx")))
            dir = dir.Parent;
        return dir?.FullName ?? throw new InvalidOperationException("Не знайдено корінь репозиторію (LocalAsr.slnx).");
    }
}

internal static class NpyReader
{
    public static float[] LoadFloats(string path)
    {
        var bytes = File.ReadAllBytes(path);
        int major = bytes[6];
        int headerStart = major == 1 ? 10 : 12;
        int headerLength = major == 1 ? BitConverter.ToUInt16(bytes, 8) : (int)BitConverter.ToUInt32(bytes, 8);
        var header = Encoding.ASCII.GetString(bytes, headerStart, headerLength);

        bool isDouble = header.Contains("<f8");
        if (!isDouble && !header.Contains("<f4")) throw new NotSupportedException(header);

        int size = isDouble ? 8 : 4;
        int dataStart = headerStart + headerLength;
        var result = new float[(bytes.Length - dataStart) / size];
        for (int i = 0; i < result.Length; i++)
            result[i] = isDouble
                ? (float)BitConverter.ToDouble(bytes, dataStart + i * size)
                : BitConverter.ToSingle(bytes, dataStart + i * size);
        return result;
    }
}

internal static class WavWriter
{
    public static void Write(string path, short[] samples, int sampleRate)
    {
        int dataLength = samples.Length * 2;
        using var writer = new BinaryWriter(File.Create(path));
        writer.Write("RIFF"u8);
        writer.Write(36 + dataLength);
        writer.Write("WAVE"u8);
        writer.Write("fmt "u8);
        writer.Write(16);
        writer.Write((short)1);
        writer.Write((short)1);
        writer.Write(sampleRate);
        writer.Write(sampleRate * 2);
        writer.Write((short)2);
        writer.Write((short)16);
        writer.Write("data"u8);
        writer.Write(dataLength);
        foreach (var sample in samples) writer.Write(sample);
    }
}