import soundfile as sf

data, rate = sf.read("testdata/sample.wav", dtype="int16")
sf.write("testdata/sample.mp3", data, rate, format="MP3")
print(data.shape, rate)