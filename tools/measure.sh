#!/usr/bin/env bash
# Speed and memory benchmark (macOS/Linux counterpart of measure.ps1).
# The model is loaded once per configuration, each file is transcribed RUNS times;
# the first run is cold, the mean is computed over the rest. Usage: ./tools/measure.sh  (or RUNS=5 ./tools/measure.sh)
set -eo pipefail
cd "$(dirname "$0")/.."
RUNS=${RUNS:-3}
dotnet build -c Release > /dev/null
CLI=src/LocalAsr.Cli/bin/Release/net10.0/LocalAsr.Cli
audio=(--audio testdata/audio/audio-1.mp3 --audio testdata/audio/en-audio-4.mp3 --audio testdata/audio/en-audio-6.mp3)
csv=testdata/measure.csv; log=testdata/measure.log
rm -f "$csv" "$log"
# Peak process memory: macOS reports bytes (-l), Linux reports kilobytes (-v).
if [ "$(uname)" = Darwin ]; then TIME="/usr/bin/time -l"; else TIME="/usr/bin/time -v"; fi

for m in whisper-small whisper-medium; do
  for mode in cache no-cache; do
    flag=""; if [ "$mode" = no-cache ]; then flag="--no-cache"; fi
    echo "=== $m, $mode ===" | tee -a "$log"
    $TIME "$CLI" --model models/$m "${audio[@]}" --bench "$RUNS" --csv "$csv" $flag 2>&1 | tee -a "$log"
  done
done

echo; echo "=== Summary ==="
grep -E "^===|Model:|[Mm]aximum resident set size" "$log"