import re, pathlib, jiwer

root = pathlib.Path("testdata")

def read(p):
    t = p.read_text(encoding="utf-8-sig")
    t = re.sub(r"=+\s*Результат\s*=+", " ", t)
    t = re.split(r"=+\s*Готово\s*=+", t)[0]
    t = t.lower().replace("’", "'").replace("ʼ", "'")
    t = re.sub(r"[^\w\s']", " ", t)
    return re.sub(r"\s+", " ", t).strip()

print("| Запис | Мова | Модель | Слів | WER, % | CER, % | Заміни | Пропуски | Вставки |")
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
    print(f"Разом {lang} {model}: {n} слів, WER {e / n * 100:.1f} %")