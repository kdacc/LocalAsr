import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

processor = WhisperProcessor.from_pretrained("openai/whisper-small")
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
features = torch.from_numpy(np.load("testdata/reference_mel.npy"))

ids = model.generate(features, language="uk", task="transcribe", num_beams=1, do_sample=False)
print(ids[0].tolist())
print(processor.batch_decode(ids, skip_special_tokens=True)[0])