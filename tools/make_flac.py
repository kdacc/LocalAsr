import numpy as np
import soundfile as sf

data, rate = sf.read("testdata/sample.wav", dtype="int16")
sf.write("testdata/sample_stereo.flac", np.stack([data, data], axis=1), rate, format="FLAC", subtype="PCM_16")