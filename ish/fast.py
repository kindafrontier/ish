"""Calibrate on your own prompts. Reject any mode that changes a greedy token."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TextIO

from .engine import MODES, Sample, command, generate, resident
from .span import edit


@dataclass(frozen=True, slots=True)
class Trial:
    task: str
    mode: str
    repeat: int
    input_tokens: int
    output_tokens: int
    decode_tps: float
    accepted: float
    first_ms: float
    elapsed_ms: float
    digest: str
    first_diff: int | None


def record(name: str, mode: str, index: int, size: int, sample: Sample, ref: tuple[int, ...]) -> Trial:
    ids = sample.ids
    common = min(len(ids), len(ref))
    diff = next((i for i in range(common) if ids[i] != ref[i]), None)
    if diff is None and len(ids) != len(ref):
        diff = common
    digest = hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()
    return Trial(name, mode, index, size, len(ids), sample.decode_tps, sample.accepted,
                 round(sample.first_ms, 3), round(sample.elapsed_ms, 3), digest, diff)


def recommend(rows: list[Trial]) -> str | None:
    # An unstable baseline also invalidates the comparison.
    if any(r.first_diff is not None and r.mode == "nospec" for r in rows):
        return None
    qualified = {}
    for mode in MODES:
        subset = [r for r in rows if r.mode == mode]
        if subset and all(r.first_diff is None for r in subset):
            qualified[mode] = statistics.median(r.elapsed_ms for r in subset)
    return min(qualified, key=qualified.__getitem__) if qualified else None


def race(pipes: tuple[TextIO, TextIO], name: str, ids: list[int], limit: int, repeats: int) -> list[Trial]:
    rows = []
    reference = ()
    for index in range(repeats):
        for mode in MODES[index % 3:] + MODES[:index % 3]:
            sample = generate(pipes, mode, ids, limit)
            reference = reference or sample.ids
            rows.append(record(name, mode, index, len(ids), sample, reference))
    return rows


def encode(models: Path, prompt: str) -> list[int]:
    from tokenizers import Tokenizer

    if not isinstance(prompt, str) or not prompt.strip() or "<|" in prompt:
        raise ValueError("Expected a plain user message without control tokens")
    tokenizer = Tokenizer.from_file(str(models / "tokenizer-compat/tokenizer.json"))
    text = ("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>")
    return tokenizer.encode(text, add_special_tokens=False).ids


def revise(args: argparse.Namespace, pipes: tuple[TextIO, TextIO]) -> None:
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.models / "tokenizer-compat/tokenizer.json"))
    source = args.edit.read_text()
    fenced = f"```python\n{source.rstrip(chr(10))}\n```"
    prompt = encode(args.models, f"{args.instruction} Return the entire updated file in a Python code block.\n\n{fenced}")
    draft = tokenizer.encode(fenced, add_special_tokens=False).ids + [248046]
    run = edit(pipes, prompt, draft, args.limit)
    output = run.ids
    if args.check:
        reference = generate(pipes, "nospec", prompt, args.limit)
        if reference.ids != output:
            print("Span differed. Returning the greedy output.", file=sys.stderr)
            output = reference.ids
    print(tokenizer.decode(output))
    if output[-1] not in (248044, 248046):
        raise SystemExit("Output truncated. Increase --limit within the context budget.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--suite", type=Path)
    inputs.add_argument("--edit", type=Path, help="Experimental span edit of a Python file")
    parser.add_argument("--instruction")
    parser.add_argument("--check", action="store_true", help="Recompute edit with greedy fallback")
    parser.add_argument("--limit", type=int, default=384)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--suffix", type=int, choices=range(4, 17), default=12)
    args = parser.parse_args()
    if args.edit:
        if not args.instruction:
            parser.error("--edit requires --instruction")
        with resident(command(args.engine, args.models, args.suffix)) as pipes:
            revise(args, pipes)
        return
    prompts = json.loads(args.suite.read_text())
    if not all((isinstance(prompts, dict), prompts, args.repeat > 0)):
        parser.error("Supply a nonempty JSON object of named prompts and a positive repeat count")
    with resident(command(args.engine, args.models, args.suffix)) as pipes:
        for name, prompt in prompts.items():
            ids = encode(args.models, prompt)
            rows = race(pipes, name, ids, args.limit, args.repeat)
            print(json.dumps({"name": name, "suffix": args.suffix, "selected": recommend(rows),
                              "trials": [asdict(row) for row in rows]}), flush=True)


if __name__ == "__main__":
    main()
