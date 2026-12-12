"""Paired generation for HumanEval or GSM8K. This command never executes model output."""
from __future__ import annotations

import argparse
import gzip
import json
import re
from contextlib import ExitStack
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from textwrap import indent
from typing import TYPE_CHECKING, TextIO

from cases import FENCE, chat
from ish.engine import STOPS, generate, resident
from ish.rolling import Configuration, Pipes, counters, digest, timings

if TYPE_CHECKING:
    from tokenizers import Tokenizer

CODE = "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"
MATH = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"


@dataclass(frozen=True, slots=True)
class Task:
    name: str
    ids: tuple[int, ...]
    answer: str = ""
    entry: str = ""


def humaneval(tok: Tokenizer, raw: bytes, body: bool) -> list[Task]:
    result = []
    for line in gzip.decompress(raw).splitlines():
        data = json.loads(line)
        prompt = data["prompt"]
        prefix = FENCE+"python\n"
        if body:
            message = ("Finish the Python function in the open code block below. Continue directly with "
                       "the indented body, then close the block. Do not repeat any given code or comments.")
            prefix += prompt
        else:
            message = ("Complete the following Python function. Output ONLY valid Python code "
                       f"(either the full function or its body) inside a {FENCE}python code block, "
                       f"with no explanations.\n\n{FENCE}python\n{prompt}{FENCE}")
        result.append(Task(data["task_id"], chat(tok, message, prefix), entry=data["entry_point"]))
    return result


def completion(text: str, entry: str) -> str:
    body = text.split(FENCE, 1)[0].strip("\n")
    if re.search(rf"^\s*def\s+{re.escape(entry)}\b", body, re.MULTILINE):
        return "\n" + body
    return body if body.startswith((" ", "\t")) else indent(body, "    ")


def gsm(tok: Tokenizer, raw: bytes) -> list[Task]:
    result = []
    for i, line in enumerate(raw.splitlines()[:200]):
        data = json.loads(line)
        message = ("Solve the following grade-school math problem concisely step by step. "
                   "End your response with the final numeric answer on the last line in the exact format: "
                   f"#### <number>\n\nProblem: {data['question']}")
        answer = data["answer"].rsplit("####", 1)[1].strip().replace(",", "")
        result.append(Task(f"GSM8K/{i}", chat(tok, message), answer))
    return result


def tasks(suite: str, tok: Tokenizer, source: Path) -> list[Task]:
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != (MATH if suite == "math" else CODE):
        raise ValueError("Dataset digest mismatch")
    return gsm(tok, raw) if suite == "math" else humaneval(tok, raw, suite == "body")


def grade(task: Task, text: str, samples: TextIO | None) -> bool | None:
    if task.entry:
        if samples is not None:
            row = {"task_id": task.name, "completion": completion(text, task.entry)}
            print(json.dumps(row), file=samples)
        return None
    predicted = re.search(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*$", text)
    return bool(predicted and Decimal(predicted[1].replace(",", "")) == Decimal(task.answer))


def measure(cfg: Configuration, pipes: Pipes, tok: Tokenizer, job: Task, mode: str,
            suite: str, samples: TextIO | None) -> None:
    answer = generate(pipes, mode, list(job.ids), 512, cfg.window)
    stats = counters(pipes, cfg)
    ids = answer.ids[:-1] if answer.ids[-1] in STOPS else answer.ids
    score = grade(job, tok.decode(list(ids), skip_special_tokens=False), samples)
    print(json.dumps({"suite": suite, "case": job.name, "policy": mode, "input": len(job.ids),
                      "prompt_hash": digest(job.ids), "id_hash": digest(answer.ids), "passed": score,
                      "copied": stats.copied, "drafted": stats.drafted, **timings(answer)}), flush=True)


def main() -> None:
    from tokenizers import Tokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["code", "body", "math"])
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--samples", type=Path, help="Write untrusted HumanEval completions in a new directory")
    args = parser.parse_args()
    cfg = (Configuration(args.engine, args.models, 65536, 12, roll=2048) if args.suite == "math"
           else Configuration(args.engine, args.models, 65536, 7, copy=512))
    tok = Tokenizer.from_file(str(cfg.models / "tokenizer-compat/tokenizer.json"))
    jobs = tasks(args.suite, tok, args.data)
    modes = ("base", "hybrid")
    with ExitStack() as stack:
        output: dict[str, TextIO] = {}
        if args.samples:
            args.samples.mkdir()
            for name in modes:
                output[name] = stack.enter_context((args.samples/f"{name}.jsonl").open("x"))
        pipes = stack.enter_context(resident(cfg.command()))
        counters(pipes, cfg)
        prime = chat(tok, "Briefly explain the difference between a river delta and an estuary and give one example of each.")
        generate(pipes, "hybrid", list(prime), 96, cfg.window)
        for i, task in enumerate(jobs):
            for mode in modes[::1 if i%2 == 0 else -1]:
                measure(cfg, pipes, tok, task, mode, args.suite, output.get(mode))


if __name__ == "__main__":
    main()
