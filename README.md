# ish.

**200 patterned JSON records in 397 ms on one RTX 5090.** We gave Qwen4-35B-A3B a [public 98-token prompt](https://github.com/jesdga95/basalt/blob/6e3452c2b132afd61989f581e1608c05b5718bcc/data/bench/struct.ids). It generated 7,229 output tokens in a single stream. The upstream hybrid decoder took 5.22 seconds. Every output token matched greedy decoding across all five runs.

[![Time to generate 200 patterned JSON records on an RTX 5090. Upstream hybrid took 5.22 seconds and ish took 397 milliseconds.](benchmarks/rtx5090/ish.png)](benchmarks/ROLL.md)

The prompt asks for a sequence of IDs, cycling categories and values that increase by seven. After the model writes a few rows, ish predicts the next ones and checks thousands of tokens in a single pass. The model scores every position. A mismatch ends the draft and the model supplies the correction.

**The structure matters.** That's 18,216 output tokens/s including prefill on this task. Four open-ended prompts ran at 812 tokens/s with ish and 813 upstream. The gain depends on how much of the answer you can predict.

[Reproduce the measurements](benchmarks/ROLL.md) · [Inspect the raw timings and outputs](benchmarks/rtx5090/) · [Read the CUDA changes](roll.patch)

## Try the numbers without a GPU

Use Python 3.11 or later. From the repository root, run

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
python benchmarks/verify_release.py
ish-bench --model replay benchmarks/answers.json
python -m unittest discover -s tests
python -m unittest discover -s benchmarks
```

The verifier recomputes rates, checks output hashes, repeats the task checks and compares token IDs with greedy decoding. [With the tokenizer](benchmarks/ROLL.md#verify-the-inputs) it also rebuilds the exact input IDs and checks the text against the saved tokens. Replay uses saved answer grades.

## Where it helps

| Workload | Upstream hybrid | ish | ish matches greedy | ish passes task checks |
| --- | ---: | ---: | ---: | ---: |
| 7 patterned prompts, including the JSON above | 1,527 | 9,824 | 35/35 | 35/35 |
| 12 additional patterned prompts | 1,569 | 6,761 | 30/36 | 33/36 |
| 8 table conversions | 1,308 | 11,539 | 40/40 | 40/40 |
| 11 small Python edits | 1,509 | 5,583 | 50/55 | 55/55 |
| 4 open-ended prompts | 813 | 812 | 20/20 | ungraded |

Numbers are median **output tokens per second**, including prefill. Each prompt gets equal weight. We alternated which decoder went first. We ran five pairs per prompt and three for the additional set. Timings start with sending token IDs to a resident model and end when the engine finishes. They exclude model loading, tokenization, text rendering and grading.

One of the extra tasks stopped one row early. With the caller supplying the expected line count, ish retried three requests and returned **36/36 correct files at 6,356 tokens/s** including retries. We added the count check after seeing this failure and retested on those same tasks.

The same JSON task at **32,743 input tokens** took **2.25 seconds** (3,214 output tokens/s). At **65,467** it took **5.65 seconds** (1,279 tokens/s), or **3.09 seconds** (2,343 tokens/s) with experimental FP8 KV. We added background text ahead of the instruction to measure the cost of a longer prompt. [See the full context sweep, sampled prose, code and math results.](benchmarks/ROLL.md#longer-inputs)

When the model had to [look up a job in a render queue](benchmarks/ROLL.md#finding-a-job-in-the-prompt) and generate all 256 filenames, ish returned only 9/36 exact files with BF16 KV. Upstream hybrid returned 12/36. Both often stopped early. After seeing this, we gave an [optional decoder](benchmarks/ROLL.md#supplying-the-line-count) the line count, 256. It got 36/36 files exactly right on the same BF16 cases. With FP8 KV, all 36 files had 256 lines, but three contained wrong filenames.

### Generate, edit and convert

[Build the engine and download the pinned checkpoint](benchmarks/ROLL.md#build-the-decoder) first. The following commands write model output to stdout and diagnostics to stderr. They leave source files untouched.

```sh
ish-fast --engine engine/ish_fast --models models --expect-lines 96 \
  --prompt 'Return CSS only, no fences. Define 96 padding utility classes, one per line, named .pad-1 through .pad-96 in order. Each has one property, padding, equal to its class number multiplied by 4 in pixels. Write the literal pixel value in each rule.'

ish-fast --engine engine/ish_fast --models models --limit 1152 \
  --edit benchmarks/sources/engine.py.in --instruction 'Rename the function generate to decode and change nothing else.' --check

printf 'id,name\n1,Oak\n2,Ash\n3,Elm\n4,Yew\n' > trees.csv
ish-fast --engine engine/ish_fast --models models --table trees.csv \
  --instruction 'Output JSON Lines with integer id and string name.' --expect-lines 4
```

- **Generate** with `--prompt` or pipe text into `--prompt -`. The new predictor uses recent output tokens. It has no access to a reference answer. Upstream DFlash2 and suffix matching handle ordinary stretches.
- **Edit** with `--edit`. The model can verify long spans of the original file. **Convert** with `--table`. The first two generated rows suggest a format for the remaining CSV values. Both workloads reuse input.
- **Check** with `--expect-lines N` or `--expect-items N`. A wrong count or missing stop triggers a retry with upstream hybrid. If the retry also fails the count, the tool withholds the answer. These checks verify shape. You still need to validate the contents.
- **Constrain** with the optional `engine/ish_lines` and `--constrain-lines N` for a greedy prompt. This changes the stop decision when the model uses standalone newline tokens. Use it only if you know the count. It can change the output even when the unconstrained engine matches greedy.
- **Compare** with `--check` to run greedy decoding too and return its output on disagreement. Wider batches can change floating-point results. Use `total_ms` to include retries, checking and detokenization.

For your own set of prompts, give `--suite` a JSON object mapping names to prompts. The tuner rotates mode order and picks the lowest median latency among modes that matched every greedy token.

```sh
ish-fast --engine engine/ish_fast --models models --suite benchmarks/prompts.json --block 2048
```

### Sample with a fixed seed

For the optional sampler, add `--with-sampling` to the [build command](benchmarks/ROLL.md#build-the-decoder). It produces `engine/ish_sample` alongside `engine/ish_fast`.

```sh
ish-fast --engine engine/ish_sample --models models --temperature 0.6 --seed 43 \
  --prompt 'Return CSS only, no fences. Define 96 padding utility classes, one per line, named .pad-1 through .pad-96 in order. Each has one property, padding, equal to its class number multiplied by 4 in pixels. Write the literal pixel value in each rule.' \
  --expect-lines 96
```

On the 200-record JSON task, sampling at temperature 0.6 reached **14,477 output tokens/s**, up from 1,336 with long drafts disabled. We tried five seeds on each of seven patterned prompts. The two sampling paths returned [identical tokens on all 35 pairs](benchmarks/ROLL.md#sampled-long-drafts). Both passed 28 checks. Both got the same inventory field wrong on all five seeds and spread CSS rules over multiple lines on two seeds.

### Serve one local chat stream

```sh
ish-fast --engine engine/ish_fast --models models --serve 8000
```

In a second terminal, try

```sh
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"ish","messages":[{"role":"user","content":"Write 60 numbered CSS color classes, one per line."}],"temperature":0,"max_tokens":2048,"stream":true}'
```

The same JSON instruction through this API took **402 ms** at the median across five streams, including tokenization and HTTP. First text arrived in 20 ms. The chat template used 109 input tokens.

To enable sampled chat, start `ish-fast --engine engine/ish_sample --models models --serve 8000 --allow-sampling` and send a temperature between 0 and 2. With a positive temperature, you can supply an integer `seed` in the request. Use the standard engine for `--reasoning`.

This is a small, single-request loopback server for trusted clients. It supports text chat, streaming and usage reporting. Keep it local. [Server options and HTTP timings](benchmarks/ROLL.md#local-chat).

### Finish, verify and compare answers

In an earlier [228-question run](benchmarks/README.md#answer-recovery), a reasoning model left 49 answers blank after 9,616 tokens. Another 384 tokens of thinking solved none of those 49. Closing the thought and starting the requested answer format recovered **28 correct answers**. Replaying the long prompts cost an extra 487,709 input tokens compared with the separate full-budget run.

Stop the greedy server first. Start the reasoning server in its place.

```sh
ish-fast --engine engine/ish_fast --models models --serve 8000 --reasoning
```

In the other terminal, run

```sh
ish-finish --model ish 'What is 17 times 23? End with a number in \boxed{}.'
ish-verify --model ish --samples 5 --workers 1 --check '17*23' 'What is 17 times 23? End with just the number.'
ish-bench --model ish benchmarks/example.json
```

- `ish-finish` reserves 384 of 10,000 output tokens for a retry when reasoning runs out of room and leaves a blank answer. Use `--complete-partial` to include unfinished answers, or `--reserve 0` for a single request.
- `ish-verify` requires a strict majority of the requested sample count. Blanks, errors and truncation count as abstentions. Use `--workers` for smaller rounds and early stopping. Only the arithmetic expression you provide is evaluated. Agreement can still be wrong.
- `ish-bench` alternates which policy runs first and reports paired gains, losses, usage and latency. The example is a smoke test.

For an existing Qwen4-compatible chat and raw completion server, use `--base` and optionally `ISH_API_KEY`. A retry resends your question and reasoning to that endpoint. Use a server you trust.

## Contributing

Try a prompt that breaks the predictor. Include the hardware, engine and model revisions, generation limit, timings, checks and first differing token. Remove credentials and private data before sharing a reproduction.

[kinda frontier.](https://kindafrontier.com/labs) · Apache-2.0 · [Notices](NOTICE)

The CUDA engine and DFlash2 implementation come from [chenwainuo/qwen4_fast](https://github.com/chenwainuo/qwen4_fast). We supply the long-draft patch, clients, verification tools and benchmarks. Download weights and the tokenizer separately.
