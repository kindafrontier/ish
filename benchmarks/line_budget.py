"""Supply a count to the optional constrained engine and grade every filename."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING

from audit import Row, compare, durations, need, policy, proof
from cases import Case, cases, chat, validate
from ish.engine import generate, resident
from ish.expect import Lines, matches
from ish.lines import constraints, generate_file
from ish.rolling import Configuration, Pipes, counters, digest, timings

if TYPE_CHECKING:
    from tokenizers import Tokenizer

REQUIRED = 256


@dataclass(frozen=True, slots=True)
class Receipt:
    row: Row
    required: int
    extended: int
    closed: int
    delivered: bool
    total_ms: float


def parse(line: str) -> Receipt:
    data = json.loads(line)
    fields = ("required", "extended", "closed", "delivered", "total_ms")
    meta = {key: data.pop(key) for key in fields}
    row = Row(suite="catalog", policy="hybrid", suffix=12, copy=0, first_diff=None, **data)
    return Receipt(row=row, **meta)


def check(run: Receipt, control: Row, tok: Tokenizer | None) -> None:
    r = run.row
    need((r.case, r.rep, r.identity()) == (control.case, control.rep, control.identity()), "Wrong control")
    need(run.required == REQUIRED, "Wrong number of filenames")
    need(type(run.extended) is int and 0 <= run.extended <= REQUIRED-3, "Invalid continuation count")
    need(type(run.closed) is int and run.closed in (0, 1), "Invalid final stop count")
    need(r.elapsed_ms <= run.total_ms and isfinite(run.total_ms), "Invalid total time")
    durations(r)
    policy(r)
    ids, answer = proof(r, tok)
    delivered = r.stopped and matches(Lines(REQUIRED), answer)
    need(delivered is run.delivered, "Wrong delivery decision")
    need(run.extended <= ids.count(198) and (not run.closed or ids[-1] == 248046), "Inconsistent stop")
    need(r.valid is (delivered and validate(r.case, answer)), "Wrong file grade")
    compare(r, ids, ids, answer)


def report(path: Path, controls: list[Row], tok: Tokenizer | None) -> None:
    with path.open() as file:
        rows = [parse(line) for line in file]
    expected = [r for r in controls if r.policy == "hybrid"]
    need(len(rows) == len(expected) > 0, "Missing constrained run")
    for run, control in zip(rows, expected, strict=True):
        check(run, control, tok)
    print(f"{path.stem} {sum(r.delivered for r in rows)} delivered, "
          f"{sum(r.row.valid is True for r in rows)}/{len(rows)} exact manifests, "
          f"{sum(r.extended > 0 for r in rows)} required continuation.")


def record(tok: Tokenizer, pipes: Pipes, cfg: Configuration, job: Case, rep: int) -> None:
    run = generate_file(pipes, cfg, list(job.ids), job.limit, tok, REQUIRED)
    sample = run.sample
    print(json.dumps({
        "case":job.name, "rep":rep, "kv":cfg.kv, "window":cfg.window, "limit":job.limit, "roll":cfg.roll,
        "input":len(job.ids), "prompt_hash":digest(job.ids), "required":REQUIRED,
        "extended":run.extended, "closed":run.closed, "ids":sample.ids, "id_hash":digest(sample.ids),
        "answer":run.text, "delivered":run.delivered, "valid":run.delivered and validate(job.name,run.text),
        "total_ms":run.total_ms, **asdict(run.stats), **timings(sample)}), flush=True)


def main() -> None:
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=Path("engine/ish_lines"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--kv", choices=("bf16","fp8"), default="bf16")
    args = parser.parse_args()
    cfg = Configuration(args.engine, args.models, 131072, 12, roll=2048, kv=args.kv)
    tok = Tokenizer.from_file(str(cfg.models/"tokenizer-compat/tokenizer.json"))
    jobs = cases("catalog", tok, None, (8192, 32768, 65536, 114688))
    with resident(cfg.command()) as pipes:
        counters(pipes, cfg)
        prime = chat(tok, "Briefly explain the difference between a river delta and an estuary and give one example of each.")
        generate(pipes, "hybrid", list(prime), 96, cfg.window)
        for job in jobs:
            for rep in range(3):
                record(tok, pipes, cfg, job, rep)
        generate(pipes, "hybrid", list(prime), 96, cfg.window)
        need(constraints(pipes, 0) == (0,0), "Line policy leaked into a new request")


if __name__ == "__main__":
    main()
