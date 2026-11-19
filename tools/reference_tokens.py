import json
from transformers import WhisperTokenizer

tok = WhisperTokenizer.from_pretrained("openai/whisper-small")
texts = [
    " Сьогодні гарна погода, і я перевіряю роботу бібліотеки розпізнавання мовлення.",
    " Привіт, світе! 😊 Ґанок, їжак, є, ї.",
    " Hello, world. 123",
]
names = ["<|startoftranscript|>", "<|endoftext|>", "<|transcribe|>",
         "<|notimestamps|>", "<|0.00|>", "<|uk|>", "<|en|>"]

data = {
    "special": {n: tok.convert_tokens_to_ids(n) for n in names},
    "cases": [{"text": t, "ids": tok.encode(t, add_special_tokens=False)} for t in texts],
}
with open("testdata/reference_tokens.json", "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False)
print(data["special"])
print([len(c["ids"]) for c in data["cases"]])