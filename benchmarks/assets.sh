#!/usr/bin/env bash
# Download public benchmark inputs only. No model or executable is fetched.
set -euo pipefail
cd "$(dirname "$0")/.."
base=https://raw.githubusercontent.com
basalt=jesdga95/basalt/6e3452c2b132afd61989f581e1608c05b5718bcc/data/bench
aktor=aktor-lab/Qwen4-Basalt-NVFP4/03c9cbf845c20a957b8cd20bd01626d236523cc9/receipts/rtx5060ti-16gb-repin-ea100a1e-ac2ea854-20261206/speed
mkdir -p fixtures/bench

get_fixture() (
    target="fixtures/$1"
    if [[ ! -e "$target" ]]; then
        part=$(mktemp "$target.XXXXXXXX")
        trap 'rm -f -- "$part"' EXIT
        curl -fsSL --retry 3 "$base/$2" -o "$part"
        printf '%s  %s\n' "$3" "$part" | sha256sum -c --quiet -
        mv --no-clobber -- "$part" "$target"
    fi
    printf '%s  %s\n' "$3" "$target" | sha256sum -c -
)

get_fixture bench/struct.ids "$basalt/struct.ids" e18d5aa0114ed9669ad552c7762a657b2e8dca2b2a87cd3715b60af1bd76350f
get_fixture bench/prose.ids "$basalt/prose.ids" 0677b11b48ba92d4aedcfa19fb1b4cb33c20fb560b8e72f0fcd4a7e8a410521f
get_fixture bench/conv.ids "$basalt/conv.ids" d11820f93433545689cb29d964b924bb8dccae38ce3513ae07c8e33352705ca0
get_fixture recipe.txt "$aktor/speed_receipt.py" 52e2a32eece05adc29608c7fa6d1b8ec218d5b7a76237c93e6634ade6333c8a6
get_fixture code.jsonl.gz openai/human-eval/master/data/HumanEval.jsonl.gz b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef
get_fixture math.jsonl openai/grade-school-math/master/grade_school_math/data/test.jsonl 3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14
