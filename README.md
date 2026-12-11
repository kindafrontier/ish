# ish.

Four inference tools from [kinda frontier.](https://kindafrontier.com/labs) for people running language models locally.

**2,304 output tokens/s on seven small Python edits.** One RTX 5090, one request at a time, median across tasks. The upstream hybrid decoder reached 1,527 on the same edits and 808 on four fresh prompts. Span decoding reuses existing code. We haven't reached 2,000 on fresh generation.

| Tool | What it does |
| --- | --- |
| `ish-fast` | Compare greedy, DFlash2 and hybrid decoding on your prompts. Try our CUDA patch for file edits. |
| `ish-finish` | Save some output tokens for a final answer when a model spends its budget thinking. |
| `ish-verify` | Sample in parallel, require a strict majority and optionally check the result with exact arithmetic. |
| `ish-bench` | Compare answer policies and count paired wins, losses, token usage and latency. |

## Try it without a GPU

Use Python 3.11 or later. Run from the repository root.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
ish-bench --model replay benchmarks/answers.json
python benchmarks/summary.py benchmarks/rtx5090.jsonl benchmarks/holdout.jsonl
python -m unittest discover -s tests
```

Replay recomputes statistics from saved grades. It does not run a model. [See every timing and the reproduction steps](benchmarks/README.md).

## How fast can a model edit its own input?

A small change can leave most of a file intact. Our [CUDA patch](span.patch) checks the original file as a proposed answer. The model scores a long span in a single causal pass, using the existing eight-row output buffer in blocks. The decoder keeps matching tokens plus the model's first correction and discards the rest of that pass. It tries to line up the next span or hands the rest to hybrid decoding.

On the first seven edits, **five matched every greedy token**. The docstring and timing-unit edits differed. All seven passed the [task checks](benchmarks/check_edits.py). The batched path can produce different numerical results. Use `--check` to rerun greedy and return that output on disagreement. That second run costs time and is excluded from the span timings.

Once you have [built the patched engine and downloaded the weights](benchmarks/README.md#build-the-decoder), try a single edit. It prints a proposed file and leaves your source untouched.

```sh
ish-fast --engine ./engine/ish_fast --models ./models --limit 1152 \
  --edit ish/engine.py --instruction 'Rename the function generate to decode and change nothing else.' --check
```

To choose a mode for your own workload, give `--suite` a JSON object mapping names to plain prompts. The tuner rotates run order and selects the lowest median latency per prompt among modes that matched every greedy token. It returns no recommendation if the greedy reference changed.

```sh
ish-fast --engine ./engine/ish_fast --models ./models --suite benchmarks/prompts.json
```

## When thinking eats the answer budget

In one run, a model left 49 of 228 questions blank after 9,616 tokens. Letting it think for another 384 solved zero of those. Closing the thought and starting the requested answer format recovered **28 correct answers**. Resending long thoughts cost 487,709 extra input tokens across the run. See [the controls and costs](benchmarks/README.md#answer-recovery).

The commands below need a Qwen4-compatible server with chat completions, raw completions, finish reasons and usage counts. The default endpoint is `http://127.0.0.1:8000/v1`. Set `--base` and `ISH_API_KEY` if needed. Use a trusted endpoint. A retry resends the question and reasoning to that server. A local server may log both.

```sh
ish-finish --model local 'What is 17 times 23? End with a number in \boxed{}.'
ish-verify --model local --samples 5 --check '17*23' 'What is 17 times 23? End with just the number.'
ish-bench --model local benchmarks/example.json
```

- Set `--budget` and `--reserve` to control the two requests. Defaults are 10,000 and 384. A retry requires a length stop, unfinished reasoning and a blank answer. Set `--reserve 0` for one ordinary request.
- Verification counts the last line of each answer. It recognizes simple boxed results, `ANSWER:` and exact fractions. Only the caller's arithmetic expression is evaluated. No generated code is executed. Failed requests and blanks still count toward the quorum. Usage covers successful responses. Agreement can be wrong.
- A blank answer or absent majority exits with code 2. The live benchmark runs the full-budget control first and then the reserved-budget policy. It stops on endpoint errors. The tiny example is a smoke test.

## Contributing

A useful result includes the prompt, exact revisions, hardware, generation budget, elapsed times and the first mismatching token. Please strip credentials and private code. We especially want prompts where span decoding loses.

Apache-2.0. The CUDA engine and DFlash2 implementation come from [chenwainuo/qwen4_fast](https://github.com/chenwainuo/qwen4_fast). We supply the span patch, alignment logic, recovery and verification tools, benchmarks and tests. Weights are separate.
