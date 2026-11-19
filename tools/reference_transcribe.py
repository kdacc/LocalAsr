import sys
import librosa
from transformers import WhisperForConditionalGeneration, WhisperProcessor

audio, _ = librosa.load(sys.argv[1], sr=16000, mono=True)
processor = WhisperProcessor.from_pretrained("openai/whisper-small")
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")

features = processor(audio, sampling_rate=16000, return_tensors="pt").input_features
ids = model.generate(features, language="uk", task="transcribe", num_beams=1, do_sample=False)
print(processor.batch_decode(ids, skip_special_tokens=True)[0])