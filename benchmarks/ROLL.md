# How we measured ish

For the headline task, the model receives [Basalt's published structured input IDs](https://github.com/jesdga95/basalt/blob/6e3452c2b132afd61989f581e1608c05b5718bcc/data/bench/struct.ids) verbatim. It has to generate 200 records with six fields each. The decoder sees the request and the tokens it has produced so far. The test harness checks the fields after generation.

| 98 input tokens, 7,229 output tokens | First chunk | Whole request | Decode tokens/s | Output tokens/s including prefill |
| --- | ---: | ---: | ---: | ---: |
| Greedy, one reference | 18.3 ms | 19,295 ms | 375 | 375 |
| Upstream hybrid, five runs | 18.7 ms | 5,218 ms | 1,390 | 1,385 |
| ish, five runs | 18.7 ms | 397 ms | 19,117 | 18,216 |

The median latency ratio is **13.1×** against hybrid. Each run used one stream on one RTX 5090 with a resident NVFP4 Qwen4-35B-A3B model, BF16 KV, a 65,536-token window, no thinking, greedy selection and an 8,192-token output limit. All eleven outputs had the same token sequence, including the stop. [Raw runs](rtx5090/pattern.jsonl) · [Independent upstream run](rtx5090/stock-pattern.jsonl) · [Scoring code](patterns.py).

The original [Basalt benchmark](https://github.com/jesdga95/basalt/blob/6e3452c2b132afd61989f581e1608c05b5718bcc/src/program/bench_main.cpp#L531-L533) has its own generation settings. We reuse the input for a controlled test of two decoding paths in qwen4_fast. We have no head-to-head timing of other engines here.

### How the tokens arrive

![In a separate warm run ish finished at 397 ms. Upstream hybrid delivered 697 tokens in the first 500 ms.](rtx5090/ish-trace.png)

We recorded [one additional pair](rtx5090/trace.jsonl) with a client callback for every chunk. The four largest chunks arrived around 181, 252, 328 and 381 ms. Three contained 2,048 tokens each and one contained 943. Each includes one new model prediction. That leaves **7,083 accepted draft tokens** out of the 7,093 attempted. The other 146 visible tokens came from outside the accepted parts of those drafts.

The plot stops at 500 ms. Upstream hybrid went on to finish in 5.22 s. The chart shows when the client received each batch, so a high average rate can still mean a pause between batches. This trace is separate from the five timing pairs above. After building and downloading the model and fixtures, run `python benchmarks/stream_trace.py > trace.jsonl` to capture your own pair.

## Build the decoder

From the root of a clean checkout, use Linux, Git, curl, an activated Python environment, a C++17 compiler with OpenMP and the CUDA development toolkit. The tested target is `sm_120a`. Our host had one 32 GB RTX 5090 with a 575 W power limit, driver 615.71.09, CUDA compiler 13.0.88, Python 3.12.3 and tokenizers 0.23.3. Allow at least 64 GB of system RAM and space for a roughly 42 GiB download plus build files. Run one engine at a time.

```sh
python -m pip install '.[fast]' tokenizers==0.23.3 huggingface_hub
bash benchmarks/build.sh --with-baseline
hf download chenwainuo/Qwen4-35B-A3B-qwen4_fast \
  --revision 19470ce0e2f23c891123b288879d9396980a437e \
  --include 'nvfp4/*' 'tokenizer-compat/*' --local-dir models
bash benchmarks/assets.sh
bash benchmarks/reproduce.sh
```

[build.sh](build.sh) checks out [this revision of qwen4_fast](https://github.com/chenwainuo/qwen4_fast/tree/a44fa901c0f0b97e86931e35d5fd399c8128d4fd), compiles `engine/baseline` before applying [roll.patch](../roll.patch), then compiles `engine/ish_fast` with the same flags. It refuses to overwrite `engine/`. To add `engine/ish_sample`, include `--with-sampling` on the same build invocation. See [sampled long drafts](#sampled-long-drafts). Add `--with-lines` to also build [the line-count variant](#supplying-the-line-count). The earlier [span experiment](README.md) needs its own clean source tree. [Weights and tokenizer](https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast/tree/19470ce0e2f23c891123b288879d9396980a437e) are separate downloads.

[assets.sh](assets.sh) verifies SHA-256 hashes for the input files. [reproduce.sh](reproduce.sh) saves the seven patterned tasks and independent upstream controls under a fresh directory in `runs/`. The first `struct` rows are the public JSON task. Additional suites take a single name, for example `bash benchmarks/reproduce.sh plain`.

## Verify the inputs

The [saved results](rtx5090/) include timing records, SHA-256 digests of token sequences, and the first occurrence of each distinct output per case in the main paired suites. Shared outputs refer back to those IDs and decoded text. The quality and sampled prose suites contain timing, digests and grades where available. They omit generated code and reasoning traces.

For a CPU-only audit after `python -m pip install .`, run

```sh
python benchmarks/verify_release.py
python -m unittest discover -s benchmarks
```

To also rebuild the paired prompts, check input hashes, limits, text against IDs, and sampled input hashes, add the tokenizer. You can skip the full weights download.

```sh
python -m pip install tokenizers==0.23.3 huggingface_hub
hf download chenwainuo/Qwen4-35B-A3B-qwen4_fast \
  --revision 19470ce0e2f23c891123b288879d9396980a437e \
  --include 'tokenizer-compat/*' --local-dir models
bash benchmarks/assets.sh
python benchmarks/verify_release.py --assets fixtures --tokenizer models/tokenizer-compat/tokenizer.json
```

To inspect one suite, run

```sh
python benchmarks/audit.py benchmarks/rtx5090/pattern.jsonl
python benchmarks/audit.py --repeat 3 benchmarks/rtx5090/padded.jsonl \
  --contexts 1024 4096 8192 16384 32768 65536 114688
python benchmarks/counted.py --compare benchmarks/rtx5090/variations.jsonl benchmarks/rtx5090/counted.jsonl
```

Hash checks and recomputed rates can catch contradictions. Only a fresh run can independently establish latency or accuracy.

## What the clocks count

- Every run uses an already loaded engine. We send a separate warmup prompt, then start each measured request with fresh model state. No batching of requests, cached responses or reuse of another request's KV.
- The client starts the clock before sending the token IDs and stops after receiving the engine's final status. This includes prompt prefill, drafting, verification, rejected work, any CPU table proposals and transport of the output IDs. It excludes model startup, initial tokenization, final rendering, scoring, and the separate greedy comparison.
- `wall_tps` counts returned output tokens excluding the terminal stop, divided by the whole request time. Rejected draft tokens and input tokens never count. `decode_tps` removes both time to the first chunk and the visible tokens in that chunk. `first_ms` times that chunk, which can hold multiple tokens on edits.
- We report a median over repeats for each prompt, then the median across prompts. `pool/s` divides all returned tokens by the sum of all request times. The two statistics answer different questions. Timings are single-host observations. Clock speed and background traffic can change them.
- `nospec` is the one-token greedy reference. `base` uses upstream DFlash2 plus suffix matching with the long proposal path disabled in the same process. `hybrid` adds ish. Each prompt starts with `nospec`, then alternates the order of the other two modes across repeats. For the six BF16 suites with `stock-*.jsonl` files, we also generated every prompt once using the unmodified executable and compared its IDs to all `base` runs. Those extra runs are independent controls. The reported speed ratio uses paired medians.
- `same` counts exact sequence matches to `nospec`. `passed` counts semantic or format checks. `0/0` means ungraded. Agreement with a model can reproduce its errors. Batch shape and arithmetic can also change its choices. The client option `--check` pays for a second greedy run. The printed `total_ms` includes that cost.

## Longer inputs

We inserted public background text after the user tag and before the original JSON instruction, preserving all original tokens. The filler comes from [Aktor's speed test](https://github.com/aktor-lab/Qwen4-Basalt-NVFP4/blob/03c9cbf845c20a957b8cd20bd01626d236523cc9/receipts/rtx5060ti-16gb-repin-ea100a1e-ac2ea854-20261206/speed/speed_receipt.py). [cases.py](cases.py) parses two constants from that file without executing it. The context labels are targets. These are the **actual** input counts. The task never asks the model to retrieve anything from the background.

| Input tokens | BF16 first chunk | BF16 elapsed | BF16 base tokens/s | BF16 ish tokens/s | FP8 ish tokens/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 98 | 19 ms | 397 ms | 1,385 | 18,216 | — |
| 1,044 | 47 ms | 439 ms | 1,344 | 16,454 | — |
| 4,068 | 125 ms | 558 ms | 1,304 | 12,956 | — |
| 8,172 | 257 ms | 734 ms | 1,262 | 9,851 | — |
| 16,327 | 580 ms | 1,141 ms | 1,156 | 6,334 | 6,991 |
| 32,743 | 1,509 ms | 2,249 ms | 956 | 3,214 | 4,299 |
| 65,467 | 4,516 ms | 5,652 ms | 640 | 1,279 | 2,343 |
| 114,662 | 12,297 ms | 14,006 ms | 360 | 516 | 1,359 |

All rates include prefill. The first row uses the original request. The rest use a 131,072-token window, three paired repeats per length, a separate greedy reference at each length and the same 8,192 cap. Every ish result passed the record checks and matched its greedy reference. [BF16](rtx5090/padded.jsonl) · [BF16 upstream](rtx5090/stock-padded.jsonl) · [FP8](rtx5090/fp8.jsonl).

The experimental `--kv fp8` path uses sparse attention. It also changes prefill from 4,096 to 8,192 positions and groups up to 1,024 independent queries per index operation. Its in-process control shares the prefill changes. This comparison mixes precision, attention and scheduling. Validate output quality on your own data before adopting it.

## Run a different workload

| Argument to `bash benchmarks/reproduce.sh` | Cases | Output cap | Repeats per policy |
| --- | --- | ---: | ---: |
| `pattern` | [Public structured input plus six formats](patterns.py) | 8,192 or 6,144 | 5 |
| `variations` | [Twelve generated tasks](variations.py) with varying ranges, steps, widths and cycles | 4,096 | 3 |
| `plain` | [Four open-ended instructions](prompts.json) | 384 | 5 |
| `edit` | [Eleven instructions](edits.py) on two frozen Python files | 1,152 | 5 |
| `table` | [Eight conversions](transforms.py) with uneven source values | 6,144 | 5 |
| `padded` | Public structured prompt plus background at seven lengths | 8,192 | 3 |
| `fp8` | Same task, four longest lengths, experimental KV | 8,192 | 3 |
| `context` and `far` | Three shorter patterned tasks at five and two lengths | 6,144 | 3 or 1 |
| `mixed` and `mixedfar` | Four Aktor-derived prompts at five and two lengths | 256 | 3 or 1 |
| `catalog`, `catalog-fp8` | Render queue lookup and filename generation at three positions and four lengths | 6,144 | 3 |
| `sampled` | Public conversation and prose, temperature 0.6 | 1,200 | 5 |

`mixed` and `mixedfar` use our template and greedy settings. The 256-token limit makes prefill particularly important. [Inspect the mixed workloads](rtx5090/mixed.jsonl) before extrapolating a long, predictable generation to normal short answers. The far runs have one pair per prompt.

On the 256-token mixed suite, median throughput including prefill fell from 587 tokens/s at roughly 1k input to 370 at 8k and 127 at 32k. At 8k the four tasks had a median decode rate of 586 tokens/s after the first chunk. Neither mode used long drafts there. Both matched greedy for nine of twelve requests.

In the shorter patterned [context tests](rtx5090/context.jsonl), all 45 ish runs matched greedy. Only 42 passed their task checks. Both paths failed the redirect task at the 32k input target. [At the two longest targets](rtx5090/far.jsonl), both passed five of six and failed the redirect task at the 114,688 target.

### Finding a job in the prompt

We tested whether the model could use a long input, too. Each synthetic [render queue](catalog.py) contains a requested job near 5%, 50% or 95% of the rows. The model has to find its five-letter stem and frame range, then emit the exact 256 filenames in order. We keep the job at each depth fixed across lengths. The prompt gives the first and last frame. It never contains the manifest.

| Target input length | BF16 upstream hybrid | BF16 ish | FP8 upstream hybrid | FP8 ish |
| --- | ---: | ---: | ---: | ---: |
| 8,192 | 9/9 | 6/9 | 6/9 | 6/9 |
| 32,768 | 0/9 | 0/9 | 6/9 | 6/9 |
| 65,536 | 3/9 | 3/9 | 6/9 | 6/9 |
| 114,688 | 0/9 | 0/9 | 0/9 | 0/9 |
| **Exact files** | **12/36** | **9/36** | **18/36** | **18/36** |

These are three repetitions at each of three positions per length, on a 131,072-token window. We used one greedy reference per case and the in-process upstream path for each cache type. Some outputs start correctly and then skip, repeat or stop early. At 32,773 input tokens all three BF16 paths produced only 156 of 256 filenames. The large throughput numbers for padded inputs do not predict task accuracy here. [BF16 results](rtx5090/catalog.jsonl) · [FP8 results](rtx5090/catalog-fp8.jsonl).

### Supplying the line count

After seeing early stops on this suite, we ran the same 12 prompts three more times with an extra input to the decoder. The caller knows the answer should be 256 lines long. This changes the decoding policy. Treat these as repeated measurements on the same tasks, with extra information supplied to the constrained runs.

| KV precision | Original ish exact | Constrained exact | Needed a continuation | Returned 256 lines |
| --- | ---: | ---: | ---: | ---: |
| [BF16](rtx5090/constrained.jsonl) | 9/36 | 36/36 | 27/36 | 36/36 |
| [FP8](rtx5090/constrained-fp8.jsonl) | 18/36 | 33/36 | 18/36 | 36/36 |

The three incorrect files all came from the same FP8 case, with about 8k input tokens and the selected job near the end. Where the reference read `TPNYP_48491.webp`, the model repeated `TPNYP_48435.webp`. The driver verifies the count and withholds a miss. The benchmark separately compares every filename.

Build in a clean checkout, adding `--with-lines` to the build command. [The extra patch](../lines.patch) applies after `roll.patch` on its own copy. The standard, sampled and constrained executables can all be built in one invocation.

```sh
bash benchmarks/build.sh --with-baseline --with-sampling --with-lines
python benchmarks/line_budget.py > constrained.jsonl
python benchmarks/line_budget.py --kv fp8 > constrained-fp8.jsonl
ish-fast --engine engine/ish_lines --models models --constrain-lines 96 \
  --prompt 'Give an ordered list of 96 filenames. Each filename starts with clip_ followed by its number from 21001 to 21096 inclusive and ends with .webp. One filename per line. No markdown, no prose, no numbers before the filenames.'
```

The controller counts standalone line feeds (token 198). After at least two separators it can replace a premature stop inside a line with a line feed. On the requested last line it can replace a separator with a stop. Diagnostics report these changes as `extended` and `closed`. This assumes one nonblank record per line. A newline merged with punctuation, a blank line or an early stop before the third line can defeat the policy. The final check requires the requested number of nonblank lines and a stop. A truncated result is withheld. No field values or reference text enter the controller. For an unchanged stop policy use `--expect-lines`, which checks the output and can retry.

### What goes wrong

We froze the [CUDA patch](../roll.patch) before writing the extra twelve prompts. The first 64 bits of its SHA-256 seed the [generator](variations.py). These are additional in-house tests. Each decoder passed 33/36. In [the failed runs](rtx5090/variations.jsonl), ish stopped early on `meters-1` while the baseline overshot on `meters-2`. Thirty of the 36 ish responses matched greedy token for token. The table in the main README includes failures in the speed statistic.

After seeing this, we added an optional output-count check. The caller supplies the number of nonblank lines, including any header, or the expected length of a JSON array. On a missing stop or wrong count the CLI retries once with `base`. It withholds output on a second failure. [counted.py](counted.py) charges both attempts, decoding to text and the count check. A second, independent comparison measures exact file contents. On this [retest of known prompts](rtx5090/counted.jsonl), three retries brought the score to **36/36 exact files** at a median of **6,356** output tokens/s. Across all tokens and elapsed time, throughput was **4,938** tokens/s.

On edits, the model proposes different docstrings across decoding paths. All 55 ish results passed the [edit-specific checks](check_edits.py), including the five that diverged from greedy. These checks cover two small source files. The table task and edits both have the source in the request.

### Local chat

Start the greedy server with `ish-fast --engine engine/ish_fast --models models --serve 8000`. Then use a second terminal.

```sh
python benchmarks/chat.py --port 8000 --asset fixtures/bench/struct.ids \
  --tokenizer models/tokenizer-compat/tokenizer.json
```

This test sends the text of the same instruction over loopback. The chat template brings the prompt to 109 tokens. It measures from the HTTP client through response parsing, including tokenization and rendering. It alternates five nonstreaming requests with five server-sent event streams. API usage includes the final stop. The reported rate excludes it. The complete streamed response arrived in **402.1 ms** at the median, including a median 20.4 ms to first content. That is **17,978 output tokens/s**. Nonstreaming took 405.2 ms (17,842 tokens/s). The first measured nonstreaming request took 641.7 ms. All ten responses had the same text hash as the 98-token test. [Raw HTTP measurements](rtx5090/chat.jsonl).

The server binds to `127.0.0.1`, accepts one request at a time and has no authentication. It serves `GET /v1/models` and text-only `POST /v1/chat/completions` with `model=ish`, one response, temperature zero and optional `stream_options.include_usage`. Stop it before starting `--reasoning`. Reasoning mode supports nonstreaming chat with sampling plus the raw `POST /v1/completions` continuation used by `ish-finish`. It disables long drafts.

## Quality and sampled controls

We compare all 164 [HumanEval](https://github.com/openai/human-eval) tasks in two prompt formats and the first 200 [GSM8K](https://github.com/openai/grade-school-math) test questions. The output cap is 512, one pair per task, alternating order. [accuracy.py](accuracy.py) shows the exact templates. These are local paired comparisons on a fixed checkpoint. A few extra passes do not establish a change in model capability.

| Task | Upstream passes | ish passes | Upstream tokens/s | ish tokens/s | Identical outputs |
| --- | ---: | ---: | ---: | ---: | ---: |
| [HumanEval, request the full function or body](rtx5090/code.jsonl) | 144/164 | 149/164 | 1,244 | 2,188 | 72/164 |
| [HumanEval, continue from the supplied signature and docstring](rtx5090/body.jsonl) | 142/164 | 143/164 | 915 | 948 | 116/164 |
| [GSM8K, first 200](rtx5090/math.jsonl) | 191/200 | 191/200 | 1,002 | 1,002 | 200/200 |

These rates pool output tokens across all requests and divide by total measured generation time including prefill. In the first format, the wide copy path supplied **17,417 of 27,004** ish output tokens. In the body-only format it supplied **310 of 14,253**. Whole-function generation gained eight passes and lost three. Body-only generation gained four and lost three. Both formats use suffix length seven and an edit block limit of 512. Math uses generation mode.

```sh
python benchmarks/accuracy_report.py benchmarks/rtx5090/{code,body,math}.jsonl
python benchmarks/sampled.py --compare benchmarks/rtx5090/{sampled-stock,sampled}.jsonl
```

For a fresh run, use a new directory under `runs/`.

```sh
mkdir -p runs
dest=$(mktemp -d runs/quality.XXXXXXXX)
for suite in code body; do
  python benchmarks/accuracy.py "$suite" --engine engine/ish_fast --models models \
    --data fixtures/code.jsonl.gz --samples "$dest/$suite" > "$dest/$suite.jsonl"
done
python benchmarks/accuracy.py math --engine engine/ish_fast --models models \
  --data fixtures/math.jsonl > "$dest/math.jsonl"
python benchmarks/accuracy_report.py "$dest"/{code,body,math}.jsonl
```

For the [conversation and prose control](rtx5090/sampled.jsonl), we used the original [Basalt inputs](https://github.com/jesdga95/basalt/tree/6e3452c2b132afd61989f581e1608c05b5718bcc/data/bench), a 1,200-token cap and temperature 0.6, with seeds 42 through 46. Both executables used DFlash2 sampling with long drafts off. The same seeds produced the same ten output hashes. The patched engine measured 665 tokens/s on the 38-token conversation prompt and 562 on the 19-token prose prompt. The clean executable measured 664 and 560 respectively. This is ordinary sampled generation. We do not attribute the small difference to the patch.

GSM8K grades the final number after `####`. For HumanEval the command emits untrusted completions and leaves grades blank. Never run generated code on your workstation. We graded the saved run in isolated workers with a restricted filesystem, resource limits and system call filtering. Each worker had two seconds of CPU time, four seconds of wall time and a 256 MiB address space. We count exceptions, syntax failures and termination as failures. One body-only submission in each mode was killed. The public verifier checks the pairing, counts and arithmetic of the saved grades. It does not execute code or re-grade the omitted completions.

## Sampled long drafts

Use `bash benchmarks/build.sh --with-baseline --with-sampling` in a clean checkout. The additional [sample.patch](../sample.patch) applies on top of `roll.patch`. It builds a separate executable so you can run the original comparison unchanged.

```sh
mkdir -p runs
python benchmarks/sample_blocks.py > runs/sample-blocks.jsonl
python benchmarks/sample_blocks.py --audit runs/sample-blocks.jsonl \
  --tokenizer models/tokenizer-compat/tokenizer.json
python benchmarks/sampled.py --blocks --engine engine/ish_sample --models models \
  --asset fixtures/bench > runs/sampled-blocks.jsonl
nvcc -O3 -std=c++17 --use_fast_math -Iengine/csrc \
  -gencode=arch=compute_120a,code=sm_120a -Xcompiler -fopenmp \
  tests/test_sampling.cu -o runs/test_sampling -lcudart -lcublasLt
runs/test_sampling
```

We ran the [same seven patterned prompts](rtx5090/sample-blocks.jsonl) at temperature 0.6 and top-p 1 with seeds 42 to 46. Both modes use the upstream sampler over its top 64 candidates. We alternate mode order and compare to the upstream sampling path in the same process, with long drafts disabled. We raised the limit on the structured prompt from 8,192 to 16,384 tokens for both paths after one run with extra spaces hit the earlier cap.

| Sampled task | Upstream tokens/s | ish tokens/s | Same tokens | Task checks passed by each |
| --- | ---: | ---: | ---: | ---: |
| JSON, 200 records | 1,336 | 14,477 | 5/5 | 5/5 |
| CSS utilities | 1,546 | 11,239 | 5/5 | 3/5 |
| Inventory | 1,375 | 4,033 | 5/5 | 0/5 |
| CSV | 1,497 | 7,100 | 5/5 | 5/5 |
| SQL rows | 1,472 | 11,632 | 5/5 | 5/5 |
| Function calls | 1,523 | 7,716 | 5/5 | 5/5 |
| Routes | 1,385 | 8,841 | 5/5 | 5/5 |

Rates are medians including prefill. At seed 42 the JSON output used 9,628 tokens. Other seeds used 7,229. The inventory answers had the right number of rows but wrong `in_service` flags. At seeds 42 and 46 each CSS class spanned three lines. The prompt called for one. We tightened the CSS check after the command-line example exposed that error. The two paths agreed on every tested token, including the errors. That agreement can change on other inputs, hardware or builds.

We also reran the [conversation and prose control](rtx5090/sampled-blocks.jsonl) with sampled long drafts enabled. The ten output hashes still matched the unmodified executable. Median rates were 664.5 tokens/s for conversation and 561.8 for prose. You can reproduce the comparison with `python benchmarks/sampled.py --compare benchmarks/rtx5090/{sampled-stock,sampled-blocks}.jsonl`.

The sampled verifier shares BF16 output weights across 128 positions per thread block. It reuses the prefill workspace in chunks of up to 256 positions, ranks candidates with the upstream kernels and consumes random draws only until a rejection or stop. In the synthetic test, all 16,448 candidate IDs and scores matched the dense upstream projection exactly. The test also checks the next random draw after early rejection, stop and top-1 selection. The greedy path uses a separate NVFP4 projection.

For a sampled prompt, use `--temperature` above 0 and at most 2, plus an optional unsigned 64-bit `--seed`. The CLI reports the seed and reuses it on a count retry. Use greedy settings for `--check`, edits and table conversions. For the chat endpoint set `temperature` above 0 and supply an optional `seed` in the JSON body. The reasoning server keeps its own upstream sampler.

## Inside the patch

1. **Propose.** In generation mode a small predictor examines at most 1,536 recently generated tokens. It treats digit runs as fields, estimates integer steps and tracks cycling values in separate columns. It can draft across a decimal carry. It never reads a scoring function. Standard upstream suffix matching can still draw from the prompt. Edit mode instead looks for a continuation in the original input. Table mode lets the client supply a draft inferred from two rows.
2. **Score.** The engine runs a causal prefill pass on a proposed block. The NVFP4 output projection scores the full vocabulary, reusing weights across up to 64 positions per block. Each position has its own argmax. The decoder takes only the agreeing prefix and the first correction. The default maximum is 2,048 positions for generation and 512 for edits. The suffix lengths are 12 and 7 respectively.
3. **Resume.** A rejected suffix must leave no state behind. The BF16 path saves the recurrent and convolution inputs it needs to restore the accepted prefix. The FP8 path rebuilds the accepted prefix after restoring the compressed attention tail. The drafter's recent history is held in a ring until an ordinary DFlash2 step needs it. If the optional buffer cannot be allocated, the engine can replay the accepted prefix.
4. **Check.** A block pass and a one-token pass can disagree numerically. The verifier checks every retained prediction within the block pass. Use the independent `--check` run when exact agreement with single-token greedy matters.

To check recovery after a bad draft, run `python benchmarks/rejection.py --kv bf16` and `python benchmarks/rejection.py --kv fp8`. These tests deliberately inject errors at thirteen offsets in the first 260 tokens. They check the accepted prefix, the full returned sequence and the next request on the same engine. They reuse reference tokens for testing and contribute no speed data.

The C++ tests use synthetic data and the patched headers. The projection test needs the target GPU but no weights.

```sh
mkdir -p runs
c++ -std=c++17 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
  -Iengine/csrc tests/test_series.cpp -o runs/test_series
runs/test_series
nvcc -O3 -std=c++17 --use_fast_math -Iengine/csrc \
  -gencode=arch=compute_120a,code=sm_120a -Xcompiler -fopenmp \
  tests/test_head.cu -o runs/test_head -lcudart -lcublasLt
runs/test_head
```
