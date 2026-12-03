namespace LocalAsr.Audio;

internal sealed class MelSpectrogramGenerator
{
    public const int SampleRate = 16000;
    public const int NFft = 400;
    public const int HopLength = 160;
    public const int MelBins = 80;
    public const int WindowSamples = 480000; // 30 с
    public const int Frames = 3000;
    private const int FreqBins = NFft / 2 + 1; // 201

    private readonly double[] _filters;   // [m * FreqBins + k]
    private readonly int[] _firstBin;     // перший ненульовий k для смуги m
    private readonly int[] _lastBin;      // останній ненульовий k для смуги m
    private readonly double[] _cos;       // [k * NFft + n], вже помножено на вікно Ханна
    private readonly double[] _sin;

    public MelSpectrogramGenerator()
    {
        _filters = BuildFilterBank();
        _firstBin = new int[MelBins];
        _lastBin = new int[MelBins];
        for (int m = 0; m < MelBins; m++)
        {
            int first = FreqBins, last = -1;
            for (int k = 0; k < FreqBins; k++)
                if (_filters[m * FreqBins + k] > 0) { first = Math.Min(first, k); last = k; }
            _firstBin[m] = first;
            _lastBin[m] = last;
        }

        _cos = new double[FreqBins * NFft];
        _sin = new double[FreqBins * NFft];
        for (int n = 0; n < NFft; n++)
        {
            double hann = 0.5 - 0.5 * Math.Cos(2 * Math.PI * n / NFft); // періодичне вікно
            for (int k = 0; k < FreqBins; k++)
            {
                double angle = 2 * Math.PI * k * n / NFft;
                _cos[k * NFft + n] = hann * Math.Cos(angle);
                _sin[k * NFft + n] = hann * Math.Sin(angle);
            }
        }
    }

    public float[] GetFilterBankCopy() => _filters.Select(x => (float)x).ToArray();

    public float[] Generate(ReadOnlySpan<float> window)
    {
        if (window.Length > WindowSamples)
            throw new ArgumentException($"Вікно не може бути довшим за {WindowSamples} відліків.", nameof(window));

        var power = ApplyStft(window); // [k * Frames + t]

        var mel = new double[MelBins * Frames];
        for (int m = 0; m < MelBins; m++)
        {
            for (int k = _firstBin[m]; k <= _lastBin[m]; k++)
            {
                double w = _filters[m * FreqBins + k];
                if (w == 0) continue;
                int pBase = k * Frames, mBase = m * Frames;
                for (int t = 0; t < Frames; t++)
                    mel[mBase + t] += w * power[pBase + t];
            }
        }

        double max = double.NegativeInfinity;
        for (int i = 0; i < mel.Length; i++)
        {
            mel[i] = Math.Log10(Math.Max(mel[i], 1e-10));
            if (mel[i] > max) max = mel[i];
        }

        var result = new float[mel.Length];
        double floor = max - 8.0;
        for (int i = 0; i < mel.Length; i++)
            result[i] = (float)((Math.Max(mel[i], floor) + 4.0) / 4.0);
        return result;
    }

    private double[] ApplyStft(ReadOnlySpan<float> window)
    {
        const int pad = NFft / 2;
        var padded = new double[WindowSamples + NFft];

        for (int i = 0; i < window.Length; i++) padded[pad + i] = window[i];
        // відображення сигналу на краях (reflect, без повтору крайнього відліку)
        for (int j = 0; j < pad; j++)
        {
            padded[j] = padded[pad + (pad - j)];
            padded[pad + WindowSamples + j] = padded[pad + WindowSamples - 2 - j];
        }

        var power = new double[FreqBins * Frames];
        Parallel.For(0, Frames, t =>
        {
            int start = t * HopLength;
            for (int k = 0; k < FreqBins; k++)
            {
                double re = 0, im = 0;
                int tb = k * NFft;
                for (int n = 0; n < NFft; n++)
                {
                    double v = padded[start + n];
                    re += v * _cos[tb + n];
                    im += v * _sin[tb + n];
                }
                power[k * Frames + t] = re * re + im * im;
            }
        });
        return power;
    }

    private const double FSp = 200.0 / 3;
    private const double MinLogHz = 1000.0;
    private const double MinLogMel = MinLogHz / FSp;
    private static readonly double LogStep = Math.Log(6.4) / 27.0;

    private static double HzToMel(double hz) =>
        hz < MinLogHz ? hz / FSp : MinLogMel + Math.Log(hz / MinLogHz) / LogStep;

    private static double MelToHz(double mel) =>
        mel < MinLogMel ? mel * FSp : MinLogHz * Math.Exp(LogStep * (mel - MinLogMel));

    private static double[] BuildFilterBank()
    {
        double melMax = HzToMel(SampleRate / 2.0);
        var hz = new double[MelBins + 2];
        for (int i = 0; i < hz.Length; i++)
            hz[i] = MelToHz(melMax * i / (MelBins + 1));

        var filters = new double[MelBins * FreqBins];
        for (int m = 0; m < MelBins; m++)
        {
            double left = hz[m], center = hz[m + 1], right = hz[m + 2];
            double norm = 2.0 / (right - left);
            for (int k = 0; k < FreqBins; k++)
            {
                double f = (double)k * SampleRate / NFft;
                double lower = (f - left) / (center - left);
                double upper = (right - f) / (right - center);
                filters[m * FreqBins + k] = Math.Max(0.0, Math.Min(lower, upper)) * norm;
            }
        }
        return filters;
    }
}
