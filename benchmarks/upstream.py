"""Check the in-process base mode against an independently built, unmodified engine."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer

from audit import audit_prompts, need, read
from cases import cases, chat
from ish.engine import command, generate, resident
from ish.rolling import digest, timings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--asset", type=Path)
    parser.add_argument("--repeat", type=int, default=5, help="Paired repetitions in the supplied receipt")
    parser.add_argument("--contexts", type=int, nargs="+", default=[1024, 4096, 8192, 16384, 32768])
    args = parser.parse_args()
    tok = Tokenizer.from_file(str(args.models / "tokenizer-compat/tokenizer.json"))
    rows = read(args.receipt, args.repeat, args.contexts, tok)
    audit_prompts(rows, tok, args.contexts, args.asset)
    first = rows[0]
    jobs = cases(first.suite, tok, args.asset, tuple(args.contexts))
    need(len({(r.window, r.suffix, r.kv) for r in rows}) == 1, "Mixed engine settings")
    with resident(command(args.engine, args.models, first.suffix, first.window, first.kv)) as pipes:
        prime = chat(tok, "Briefly explain the difference between a river delta and an estuary and give one example of each.")
        generate(pipes, "hybrid", list(prime), 96, first.window)
        for job in jobs:
            sample = generate(pipes, "hybrid", list(job.ids), job.limit, first.window)
            hashes = {r.id_hash for r in rows if r.case == job.name and r.policy == "base"}
            match = hashes == {digest(sample.ids)}
            print(json.dumps({"case": job.name, "input": len(job.ids), "prompt_hash": digest(job.ids),
                              "id_hash": digest(sample.ids), "match": match, **timings(sample)}), flush=True)
            need(match, f"Unmodified engine differs on {job.name}")


if __name__ == "__main__":
    main()
