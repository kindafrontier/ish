# Earlier file edits and answer recovery

For the current release, use the [long-draft build and benchmarks](ROLL.md). The historical instructions below are for the smaller span experiment. Use a separate clean checkout if you want to run both.

## Build the decoder

We ran one RTX 5090 (32 GB, 575 W limit), driver 615.71.09, CUDA 13.0.2, Python 3.12.3 and tokenizers 0.23.3 on Linux. Allow at least 64 GB of system RAM and space for a 42 GiB model download. Use a trusted NVIDIA host. The following commands assume a CUDA development toolkit, Git, a C++ compiler and an activated Python environment in the repository root.

```sh
python -m pip install '.[fast]' tokenizers==0.23.3 huggingface_hub
git clone https://github.com/chenwainuo/qwen4_fast.git engine
git -C engine checkout a44fa901c0f0b97e86931e35d5fd399c8128d4fd
git -C engine apply ../span.patch
(cd engine && nvcc -O3 -std=c++17 --use_fast_math -Icsrc \
  -gencode=arch=compute_120a,code=sm_120a -Xcompiler -fopenmp \
  csrc/engine.cu -o ish_fast -lcudart -lcublasLt)
hf download chenwainuo/Qwen4-35B-A3B-qwen4_fast \
  --revision 19470ce0e2f23c891123b288879d9396980a437e \
  --include 'nvfp4/*' 'tokenizer-compat/*' --local-dir models
```

This patch targets the specific [qwen4_fast](https://github.com/chenwainuo/qwen4_fast/tree/a44fa901c0f0b97e86931e35d5fd399c8128d4fd) NVFP4 implementation and [checkpoint](https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast/tree/19470ce0e2f23c891123b288879d9396980a437e). We used BF16 KV, default DFlash2, suffix length 12, greedy decoding, thinking off and a 4,096-token context. The client reserves 16 positions. Run one engine at a time.

## Run the same prompts

```sh
python benchmarks/edits.py > edits.json
python benchmarks/edits.py --holdout > other.json
python benchmarks/span_run.py engine/ish_fast models edits.json > first.jsonl
python benchmarks/check_edits.py engine/ish_fast models edits.json > first_checks.jsonl
python benchmarks/span_run.py engine/ish_fast models other.json --edits-only > second.jsonl
python benchmarks/check_edits.py engine/ish_fast models other.json > second_checks.jsonl
python benchmarks/summary.py first.jsonl second.jsonl
```

We ran the first suite on [engine.py](sources/engine.py.in) during development. We then froze the decoder and chose four more tasks on [bench.py](sources/bench.py.in). Both suites use small Python files from this project. They do not measure repository-wide edits.

| Workload | Greedy | DFlash2 | Hybrid | ish span | Span matches greedy |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 fresh prompts | 381 | 808 | 808 | n/a | n/a |
| 7 development edits | 374 | 1,370 | 1,527 | 2,304 | 5/7 |
| 4 follow-up edits | 374 | 1,394 | 1,497 | 2,825 | 4/4 |

All speeds are output tokens per second for one stream. Each cell is the median of per-task medians over four measured runs per mode. The sum of output tokens divided by total time for span was 2,159 on the first file and 2,854 on the second. [First run](rtx5090.jsonl) · [Follow-up](holdout.jsonl)

- Start timing after the model is resident and the prompt and source have been tokenized. Include sending IDs, prefill, rejection, fallback and receiving the final IDs. Exclude loading, tokenization, text rendering, warmups, comparison and grading. Count the returned output without the stop token. No input tokens, draft attempts or rejected predictions count.
- The fresh prompts have a 384-token cap. Edits have a 1,152-token cap. Span starts with the original unmodified file in a code fence as its proposal. Each retained token was selected by the model. The original text appears in the prompt. High overlap is the reason this works.
- Each task starts with an untimed greedy reference, a short hybrid warmup and, for edits, a span warmup. Mode order rotates. The digest covers the full comma-separated ID sequence, including any final stop. The first differing index is zero-based. A divergence means the optimization did not reproduce greedy decoding.
- On the first file the docstring edit diverged at index 332 and the timing-unit edit at 564. Span was slower than hybrid for docstrings. All greedy and span edits passed a separate rerun of [exact replacements or syntax-tree checks](check_edits.py) and the hashes matched the timed runs. [First checks](rtx5090_checks.jsonl) · [Follow-up checks](holdout_checks.jsonl). These checks cover the requested changes only.
- The ordinary `ish-fast --suite` command also prints decoder-only speeds reported by the engine. Use the script above to reproduce the table.

## Answer recovery

On a separate B200 run with stock Qwen4-35B-A3B NVFP4, we scored 30 AIME 2025 and 198 GPQA questions. The two experiments used different hardware and serving paths. Scores are exploratory. We developed the formatting rule while looking at this benchmark.

| Policy | Correct / 228 | Input tokens | Output tokens |
| --- | ---: | ---: | ---: |
| Standard 10,000-token cap | 171 | 59,837 | 824,041 |
| Stop after 9,616 | 164 | 59,837 | 826,956 |
| Continue thinking | 164 | 547,350 | 845,772 |
| Close reasoning | 177 | 547,399 | 842,702 |
| Close and start the requested format | 192 | 547,546 | 828,953 |

The three continuation policies share the same 9,616-token starts. They spend up to 384 additional generated tokens only on the 49 blanks. The last policy adds `ANSWER:` or `\boxed{` when requested. Against the separate full-budget run it gained 28 and lost 7. Against the shared starts it recovered 28 with zero losses. Long prompts are processed again, so a fixed output budget can still mean higher cost and latency.

[answers.json](answers.json) contains aligned pass bits and usage totals. `ish-bench --model replay benchmarks/answers.json` computes wins, losses and a two-sided exact McNemar test. Treat the p-values as descriptive given the tuning. We omit benchmark questions, answer keys and reasoning traces. A new live run requires your own questions, grading policy and server. [example.json](example.json) illustrates the short-answer format.
