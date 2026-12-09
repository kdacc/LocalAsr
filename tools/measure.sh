#!/usr/bin/env bash
# Вимірювання швидкодії та пам'яті (аналог measure.ps1 для macOS/Linux).
# Модель завантажується один раз на конфігурацію, кожен файл транскрибується RUNS разів;
# перший прогін холодний, середнє рахується по решті. Запуск: ./tools/measure.sh  (або RUNS=5 ./tools/measure.sh)
set -eo pipefail
cd "$(dirname "$0")/.."
RUNS=${RUNS:-3}
dotnet build -c Release > /dev/null
CLI=src/LocalAsr.Cli/bin/Release/net10.0/LocalAsr.Cli
audio=(--audio testdata/audio/audio-1.mp3 --audio testdata/audio/audio-4.mp3 --audio testdata/audio/long-audio.mp3)
csv=testdata/measure.csv; log=testdata/measure.log
rm -f "$csv" "$log"
# Пікова пам'ять процесу: macOS — байти (-l), Linux — кілобайти (-v).
if [ "$(uname)" = Darwin ]; then TIME="/usr/bin/time -l"; else TIME="/usr/bin/time -v"; fi

for m in whisper-small whisper-medium; do
  for mode in cache no-cache; do
    flag=""; if [ "$mode" = no-cache ]; then flag="--no-cache"; fi
    echo "=== $m, $mode ===" | tee -a "$log"
    $TIME "$CLI" --model models/$m "${audio[@]}" --bench "$RUNS" --csv "$csv" $flag 2>&1 | tee -a "$log"
  done
done

echo; echo "=== Зведення ==="
grep -E "^===|Модель:|[Mm]aximum resident set size" "$log"
chmod +x tools/measure.sh