"""Run one stream on a resident GPU. Each request starts with empty model state."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from tokenizers import Tokenizer

from ish.table import proposer
from transforms import CONVERSIONS
from cases import Case, cases, chat, validate
from ish.engine import Sample, generate, resident
from ish.rolling import Configuration, Pipes, counters, digest, divergence, timings, validate as budget


def order(repeats: int) -> list[tuple[int, str]]:
    modes = ("base", "hybrid")
    return [(-1, "nospec")] + [(i, mode) for i in range(repeats) for mode in modes[::1 if i % 2 == 0 else -1]]


def measure(job: Case, tok: Tokenizer, pipes: Pipes, cfg: Configuration, repeats: int, suite: str) -> None:
    reference = ()
    seen: set[str] = set()
    prompt = digest(job.ids)
    budget(list(job.ids), job.limit, cfg.window)
    for i, mode in order(repeats):
        offer = proposer(tok, CONVERSIONS[job.name].rows) if suite == "table" and mode == "hybrid" else None
        sample: Sample = generate(pipes, mode, list(job.ids), job.limit, cfg.window, propose=offer)
        stats = counters(pipes, cfg)
        if mode == "nospec":
            reference = sample.ids
        text = tok.decode(list(sample.ids), skip_special_tokens=True)
        hashed = digest(sample.ids)
        proof = {} if hashed in seen else {"ids": sample.ids, "answer": text}
        seen.add(hashed)
        print(json.dumps({
            "suite": suite, "case": job.name, "policy": mode, "rep": i,
            "window": cfg.window, "suffix": cfg.suffix, "roll": cfg.roll, "copy": cfg.copy, "kv": cfg.kv,
            "input": len(job.ids), "prompt_hash": prompt, "limit": job.limit,
            "id_hash": hashed, "first_diff": divergence(sample.ids, reference),
            "valid": validate(job.name, text), **timings(sample), **asdict(stats), **proof,
        }, ensure_ascii=False), flush=True)
    print(f"Finished {job.name}", file=sys.stderr, flush=True)


def options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["pattern", "plain", "edit", "context", "table", "padded", "mixed", "variations", "catalog"])
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--asset", type=Path, help="Pinned struct.ids, speed_receipt.py or fixture directory")
    parser.add_argument("--kv", choices=["bf16", "fp8"], default="bf16")
    parser.add_argument("--window", type=int, default=65536)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--contexts", nargs="+", type=int, default=[1024, 4096, 8192, 16384, 32768])
    args = parser.parse_args()
    if args.repeat < 1 or not all(512 <= n <= 120000 for n in args.contexts):
        parser.error("Supply positive repeats and context sizes in 512..120000")
    return args


def main() -> None:
    args = options()
    cfg = (Configuration(args.engine, args.models, args.window, 7, copy=512, kv=args.kv) if args.suite == "edit"
           else Configuration(args.engine, args.models, args.window, 12, roll=2048, kv=args.kv))
    tok = Tokenizer.from_file(str(cfg.models / "tokenizer-compat/tokenizer.json"))
    jobs = cases(args.suite, tok, args.asset, tuple(args.contexts))
    with resident(cfg.command()) as pipes:
        counters(pipes, cfg)
        prime = chat(tok, "Briefly explain the difference between a river delta and an estuary and give one example of each.")
        generate(pipes, "hybrid", list(prime), 96, cfg.window)
        for job in jobs:
            measure(job, tok, pipes, cfg, args.repeat, args.suite)


if __name__ == "__main__":
    main()
