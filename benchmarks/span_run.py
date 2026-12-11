"""Measure warmed, single-request latency, including prefill and all retries."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import TextIO

from tokenizers import Tokenizer

from ish.engine import MODES, STOPS, command, generate, resident
from ish.fast import encode
from ish.span import edit


def syntax(text: str) -> bool:
    try:
        ast.parse(text.removeprefix("```python\n").removesuffix("```").strip())
    except SyntaxError:
        return False
    return True


def divergence(ids: tuple[int, ...], reference: tuple[int, ...]) -> int | None:
    diff = next((j for j, (a, b) in enumerate(zip(ids, reference)) if a != b), None)
    if diff is None and len(ids) != len(reference):
        diff = min(len(ids), len(reference))
    return diff


def run(pipes: tuple[TextIO, TextIO], prompt: list[int], draft: list[int], tok: Tokenizer,
        name: str, repeats: int) -> None:
    modes = (*MODES, "span") if draft else MODES
    limit = 1152 if draft else 384
    reference = generate(pipes, "nospec", prompt, limit).ids
    generate(pipes, "hybrid", prompt, 32)
    if draft:
        edit(pipes, prompt, draft, limit)
    for i in range(repeats):
        for mode in modes[i % len(modes):] + modes[:i % len(modes)]:
            start = perf_counter()
            if mode == "span":
                ids = edit(pipes, prompt, draft, limit).ids
            else:
                ids = generate(pipes, mode, prompt, limit).ids
            ms = (perf_counter() - start) * 1000
            n = len(ids) - int(ids[-1] in STOPS)
            digest = hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()
            diff = divergence(ids, reference)
            print(json.dumps(dict(task=name, mode=mode, repeat=i, prompt=len(prompt), tokens=n,
                                  stop=ids[-1] in STOPS, wall_ms=round(ms, 3), tps=round(n*1000/ms, 1),
                                  first_diff=diff, sha256=digest,
                                  parses=syntax(tok.decode(ids)) if draft else None)), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("edits", type=Path)
    parser.add_argument("--edits-only", action="store_true")
    args = parser.parse_args()
    tok = Tokenizer.from_file(str(args.models / "tokenizer-compat/tokenizer.json"))
    fresh = json.loads(Path(__file__).with_name("prompts.json").read_text())
    if args.edits_only:
        fresh = {}
    edits = json.loads(args.edits.read_text())
    with resident(command(args.engine, args.models, 12)) as pipes:
        for name, text in fresh.items():
            run(pipes, encode(args.models, text), [], tok, name, 4)
        for name, text in edits.items():
            original = text.split("\n\n", 1)[1]
            draft = tok.encode(original, add_special_tokens=False).ids + [248046]
            run(pipes, encode(args.models, text), draft, tok, name, 4)


if __name__ == "__main__":
    main()
