#!/usr/bin/env bash
# Розпізнавання всіх записів testdata/audio моделями small і medium для підрахунку WER (tools/wer.py).
# Аналог run.ps1 для macOS/Linux. Запуск: ./tools/run.sh
set -eo pipefail
cd "$(dirname "$0")/.."
dotnet build -c Release > /dev/null
CLI=src/LocalAsr.Cli/bin/Release/net10.0/LocalAsr.Cli

shopt -s nullglob
uk=(); en=()
for f in testdata/audio/*.wav testdata/audio/*.mp3 testdata/audio/*.flac; do
  if [[ $(basename "$f") == en* ]]; then en+=(--audio "$f"); else uk+=(--audio "$f"); fi
done

for m in small medium; do
  out=testdata/out/$m
  rm -rf "$out"; mkdir -p "$out"
  if [ ${#uk[@]} -gt 0 ]; then "$CLI" --model models/whisper-$m "${uk[@]}" --language uk --bench 1 --out-dir "$out"; fi
  if [ ${#en[@]} -gt 0 ]; then "$CLI" --model models/whisper-$m "${en[@]}" --language en --bench 1 --out-dir "$out"; fi
done
chmod +x tools/run.sh