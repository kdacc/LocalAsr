import re, sys, pathlib, jiwer
root = pathlib.Path("testdata")
def read(p):
    t = p.read_text(encoding="utf-8-sig")
    t = re.sub(r"=+\s*Результат\s*=+", " ", t)
    t = re.split(r"=+\s*Готово\s*=+", t)[0]
    t = t.lower().replace("’", "'").replace("ʼ", "'")
    t = re.sub(r"[^\w\s']", " ", t)
    return re.sub(r"\s+", " ", t).strip()
name, model = sys.argv[1], sys.argv[2]
r = read(root / "ref" / f"{name}.txt")
h = read(root / "out" / model / f"{name}.txt")
print(jiwer.visualize_alignment(jiwer.process_words(r, h)))