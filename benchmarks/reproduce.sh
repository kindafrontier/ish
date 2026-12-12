#!/usr/bin/env bash
# Each run owns a new directory. A failed audit leaves its evidence in place.
set -euo pipefail
cd "$(dirname "$0")/.."
if (( $# > 1 )); then
    echo 'Usage: bash benchmarks/reproduce.sh [pattern|plain|edit|table|variations|padded|fp8|context|far|mixed|mixedfar|catalog|catalog-fp8|sampled]' >&2
    exit 2
fi
name=${1:-pattern}
suite=$name
repeat=5
window=65536
kv=bf16
baseline=yes
extra=()
case "$name" in
    pattern) extra=(--asset fixtures/bench/struct.ids) ;;
    plain|edit|table) ;;
    variations) repeat=3 ;;
    catalog|catalog-fp8)
        suite=catalog
        window=131072
        repeat=3
        baseline=no
        if [[ "$name" == catalog-fp8 ]]; then kv=fp8; fi
        extra=(--contexts 8192 32768 65536 114688)
        ;;
    padded|fp8)
        suite=padded
        window=131072
        repeat=3
        sizes=(1024 4096 8192 16384 32768 65536 114688)
        if [[ "$name" == fp8 ]]; then
            kv=fp8
            baseline=no
            sizes=(16384 32768 65536 114688)
        fi
        extra=(--asset fixtures --contexts "${sizes[@]}")
        ;;
    context|far|mixed|mixedfar)
        baseline=no
        repeat=3
        extra=(--asset fixtures/recipe.txt --contexts 1024 4096 8192 16384 32768)
        if [[ "$name" == *far ]]; then
            suite=context
            if [[ "$name" == mixedfar ]]; then suite=mixed; fi
            window=131072
            repeat=1
            extra=(--asset fixtures/recipe.txt --contexts 65536 114688)
        fi
        ;;
    sampled) ;;
    *) echo "Unknown suite: $name" >&2; exit 2 ;;
esac
if [[ ! -x engine/ish_fast || ( "$baseline" == yes && ! -x engine/baseline ) ]]; then
    echo 'Run bash benchmarks/build.sh --with-baseline in a clean checkout first.' >&2
    exit 2
fi
tok=models/tokenizer-compat/tokenizer.json
[[ -f "$tok" ]] || { echo 'Download the pinned checkpoint in benchmarks/ROLL.md first.' >&2; exit 2; }
mkdir -p runs
out=$(mktemp -d "runs/$name.XXXXXXXX")
echo "Saving measurements in $out"
if [[ "$name" == sampled ]]; then
    for engine in baseline ish_fast; do
        python benchmarks/sampled.py --engine "engine/$engine" --models models \
            --asset fixtures/bench > "$out/$engine.jsonl"
    done
    python benchmarks/sampled.py --asset fixtures/bench --compare "$out/baseline.jsonl" "$out/ish_fast.jsonl"
    exit 0
fi
python benchmarks/roll_run.py "$suite" --engine engine/ish_fast --models models \
    --window "$window" --kv "$kv" --repeat "$repeat" "${extra[@]}" > "$out/$name.jsonl"
python benchmarks/audit.py --inputs --tokenizer "$tok" --repeat "$repeat" \
    "$out/$name.jsonl" "${extra[@]}" | tee "$out/summary.txt"
if [[ "$baseline" == yes ]]; then
    python benchmarks/upstream.py "$out/$name.jsonl" --engine engine/baseline \
        --models models --repeat "$repeat" "${extra[@]}" > "$out/stock-$name.jsonl"
    echo 'All base outputs matched the unmodified engine.'
fi
if [[ "$name" == variations ]]; then
    python benchmarks/counted.py --engine engine/ish_fast --models models > "$out/counted.jsonl"
    python benchmarks/counted.py --compare "$out/variations.jsonl" "$out/counted.jsonl"
fi
