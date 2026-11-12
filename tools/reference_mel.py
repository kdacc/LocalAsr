import sys
import numpy as np
import librosa
from transformers import WhisperFeatureExtractor

audio, _ = librosa.load(sys.argv[1], sr=16000, mono=True)
fe = WhisperFeatureExtractor.from_pretrained("openai/whisper-small")
mel = fe(audio, sampling_rate=16000, return_tensors="np").input_features

np.save("testdata/reference_audio.npy", audio)
np.save("testdata/reference_mel.npy", mel)
np.save("testdata/reference_filters.npy", fe.mel_filters)
print("audio:", audio.shape, audio.dtype)
print("mel:", mel.shape, float(mel.min()), float(mel.max()))
print("filters:", fe.mel_filters.shape)