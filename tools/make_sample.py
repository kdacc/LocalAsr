import sys
import numpy as np
import soundfile as sf

src, start, dur = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
data, rate = sf.read(src, dtype="float32", always_2d=True)
data = data.mean(axis=1)
seg = data[int(start * rate): int((start + dur) * rate)]
seg = (np.clip(seg, -1, 1) * 32767).astype(np.int16)
sf.write("testdata/sample.wav", seg, rate, subtype="PCM_16")
sf.write("testdata/sample.flac", seg, rate, format="FLAC", subtype="PCM_16")
sf.write("testdata/sample.mp3", seg, rate, format="MP3")
print("seconds:", len(seg) / rate, "rate:", rate)