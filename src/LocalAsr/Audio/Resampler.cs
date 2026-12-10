namespace LocalAsr.Audio;

/// <summary>
/// Resampler based on windowed sinc interpolation with a Kaiser window.
/// The low-pass filter removes everything above the Nyquist frequency of the output signal; there is no delay.
/// </summary>
internal static class Resampler
{
    private const int ZeroCrossings = 16;
    private const double KaiserBeta = 8.6;

    public static float[] Resample(float[] input, int inputRate, int outputRate)
    {
        if (inputRate <= 0 || outputRate <= 0)
            throw new ArgumentOutOfRangeException(nameof(inputRate), "The sample rate must be positive.");
        if (inputRate == outputRate) return input;

        int g = Gcd(inputRate, outputRate);
        int up = outputRate / g;
        int down = inputRate / g;

        double cutoff = Math.Min(1.0, (double)up / down);
        int half = (int)Math.Ceiling(ZeroCrossings / cutoff);
        int taps = 2 * half + 1;

        // Weight table for each phase: d = k - frac, where frac = p / up
        var table = new float[up * taps];
        double i0Beta = BesselI0(KaiserBeta);
        for (int p = 0; p < up; p++)
        {
            double frac = (double)p / up;
            for (int k = -half; k <= half; k++)
            {
                double d = k - frac;
                double r = d / half;
                double window = Math.Abs(r) >= 1.0
                    ? 0.0
                    : BesselI0(KaiserBeta * Math.Sqrt(1.0 - r * r)) / i0Beta;
                double x = cutoff * d;
                double sinc = Math.Abs(x) < 1e-12 ? 1.0 : Math.Sin(Math.PI * x) / (Math.PI * x);
                table[p * taps + (k + half)] = (float)(cutoff * sinc * window);
            }
        }

        int outLength = (int)Math.Ceiling((double)input.Length * up / down);
        var output = new float[outLength];
        const int block = 8192;
        int blocks = (outLength + block - 1) / block;

        Parallel.For(0, blocks, b =>
        {
            int start = b * block;
            int end = Math.Min(outLength, start + block);
            for (int n = start; n < end; n++)
            {
                long num = (long)n * down;
                int center = (int)(num / up);
                int phase = (int)(num % up);

                int j0 = center - half;
                int tStart = Math.Max(0, -j0);
                int tEnd = Math.Min(taps, input.Length - j0);

                double sum = 0;
                int tb = phase * taps;
                for (int t = tStart; t < tEnd; t++)
                    sum += input[j0 + t] * table[tb + t];
                output[n] = (float)sum;
            }
        });

        return output;
    }

    private static int Gcd(int a, int b) => b == 0 ? a : Gcd(b, a % b);

    private static double BesselI0(double x)
    {
        double sum = 1.0, term = 1.0;
        double halfX = x / 2.0;
        for (int k = 1; k < 100; k++)
        {
            term *= (halfX / k) * (halfX / k);
            sum += term;
            if (term < sum * 1e-14) break;
        }
        return sum;
    }
}