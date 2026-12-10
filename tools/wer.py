import re, pathlib, jiwer

root = pathlib.Path("testdata")

def read(p):
    t = p.read_text(encoding="utf-8-sig")
    parts = re.split(r"=+\s*\w+\s*=+", t)
    t = parts[1] if len(parts) > 1 else parts[0]
    t = t.lower().replace("’", "'").replace("ʼ", "'")
    t = re.sub(r"[^\w\s']", " ", t)
    return re.sub(r"\s+", " ", t).strip()

print("| Recording | Language | Model | Words | WER, % | CER, % | Substitutions | Deletions | Insertions |")
print("|---|---|---|---|---|---|---|---|---|")
tot = {}
for ref in sorted((root / "ref").glob("*.txt")):
    lang = "en" if ref.stem.startswith("en") else "uk"
    for model in ("small", "medium"):
        r, h = read(ref), read(root / "out" / model / ref.name)
        o = jiwer.process_words(r, h)
        n = len(r.split())
        print(f"| {ref.stem} | {lang} | {model} | {n} | {o.wer*100:.1f} | "
              f"{jiwer.cer(r, h)*100:.1f} | {o.substitutions} | {o.deletions} | {o.insertions} |")
        t = tot.setdefault((lang, model), [0, 0])
        t[0] += n
        t[1] += o.substitutions + o.deletions + o.insertions

print()
for (lang, model), (n, e) in sorted(tot.items()):
    print(f"Total {lang} {model}: {n} words, WER {e / n * 100:.1f} %")