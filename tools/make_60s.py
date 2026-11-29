import wave
src = "testdata/long2.wav"
dst = "testdata/long60.wav"
with wave.open(src, "rb") as w:
    params = w.getparams()
    frames = w.readframes(w.getnframes())
with wave.open(dst, "wb") as out:
    out.setparams(params)
    for _ in range(4):
        out.writeframes(frames)
print("done, seconds:", 4 * params.nframes / params.framerate)