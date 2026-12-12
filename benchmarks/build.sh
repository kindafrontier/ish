#!/usr/bin/env bash
# Build from a clean pinned source tree. This does not download model weights.
set -euo pipefail
cd "$(dirname "$0")/.."
baseline=no
sampling=no
lines=no
for option in "$@"; do
    case "$option" in
        --with-baseline) baseline=yes ;;
        --with-sampling) sampling=yes ;;
        --with-lines) lines=yes ;;
        *) echo "Usage: bash benchmarks/build.sh [--with-baseline] [--with-sampling] [--with-lines]" >&2; exit 2 ;;
    esac
done
if [[ -e engine || -L engine ]]; then
    echo "The engine path is in use. Choose a clean checkout or move that directory first." >&2
    exit 2
fi
revision=a44fa901c0f0b97e86931e35d5fd399c8128d4fd
scratch=$(mktemp -d "$PWD/.ish-build.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
git -C "$scratch" init -q
git -C "$scratch" fetch --no-tags --depth 1 https://github.com/chenwainuo/qwen4_fast.git "$revision"
git -C "$scratch" checkout --detach -q FETCH_HEAD
[[ $(git -C "$scratch" rev-parse HEAD) == "$revision" ]]

compile_decoder() {
    local src=${2:-"$scratch/csrc"}
    nvcc -O3 -std=c++17 --use_fast_math -I"$src" \
        -gencode=arch=compute_120a,code=sm_120a -Xcompiler -fopenmp \
        "$src/engine.cu" -o "$scratch/$1" -lcudart -lcublasLt
}
if [[ "$baseline" == yes ]]; then
    compile_decoder baseline
fi
git -C "$scratch" apply --check "$PWD/roll.patch"
git -C "$scratch" apply "$PWD/roll.patch"
compile_decoder ish_fast
if [[ "$lines" == yes ]]; then
    mkdir "$scratch/lines"
    cp -R "$scratch/csrc" "$scratch/lines/"
    git -C "$scratch" apply --directory=lines "$PWD/lines.patch"
    compile_decoder ish_lines "$scratch/lines/csrc"
fi
if [[ "$sampling" == yes ]]; then
    git -C "$scratch" apply --check "$PWD/sample.patch"
    git -C "$scratch" apply "$PWD/sample.patch"
    compile_decoder ish_sample
fi
mv -T --no-clobber -- "$scratch" engine
[[ ! -d "$scratch" ]]
trap - EXIT
echo "Built engine/ish_fast for sm_120a"
if [[ "$lines" == yes ]]; then echo "Built engine/ish_lines for sm_120a"; fi
if [[ "$sampling" == yes ]]; then echo "Built engine/ish_sample for sm_120a"; fi
