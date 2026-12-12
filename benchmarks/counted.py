"""Time the optional caller-supplied line counts on the same 12 variation prompts."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from math import isfinite
from pathlib import Path
from statistics import median

from audit import Row, need, read
from cases import cases, chat, validate
from ish.engine import generate, resident
from ish.expect import Lines, matches
from ish.rolling import Configuration, counters, deliver, digest, timings
from variations import VARIATIONS


@dataclass(frozen=True, slots=True)
class Attempt:
    case: str
    rep: int
    lines: int
    prompt_hash: str
    fast_hash: str
    mode: str
    chosen_hash: str
    tokens: int
    delivered: bool
    correct: bool
    fast_ms: float
    retry_ms: float
    total_ms: float


def accepted(result: Row, candidates: list[Row], lines: int) -> bool:
    text = next((r.answer for r in candidates if r.id_hash == result.id_hash and r.answer is not None), None)
    if text is None:
        raise ValueError("Missing counted output")
    return result.stopped and matches(Lines(lines), text)


def check_timing(row: Attempt) -> None:
    need(row.lines == VARIATIONS[row.case].lines, "Unexpected output requirement")
    need(row.mode in ("hybrid", "base"), "Invalid routing")
    need(0 < row.fast_ms <= row.total_ms and isfinite(row.total_ms), "Invalid request time")
    need(row.retry_ms >= 0 and row.fast_ms+row.retry_ms <= row.total_ms, "Missing retry time")
    need((row.mode == "base") == (row.retry_ms > 0), "Inconsistent retry")


def inspect(row: Attempt, runs: list[Row]) -> None:
    check_timing(row)
    candidates = [r for r in runs if r.case == row.case and r.prompt_hash == row.prompt_hash]
    fast = [r for r in candidates if r.policy=="hybrid" and r.id_hash==row.fast_hash]
    need(bool(fast), "Unknown first result")
    need(accepted(fast[0], candidates, row.lines) == (row.mode=="hybrid"), "Wrong retry decision")
    need(row.mode == "base" or row.fast_hash == row.chosen_hash, "First output changed")
    finals = [r for r in candidates if r.policy==row.mode and r.id_hash==row.chosen_hash]
    need(bool(finals), "Missing evidence for selected output")
    result = finals[0]
    need(row.delivered is accepted(result, candidates, row.lines), "Incorrect line count")
    need(row.tokens == (result.tokens if row.delivered else 0), "Incorrect delivered count")
    need(row.correct == (row.delivered and result.valid), "Incorrect content score")


def report(path: Path, runs: list[Row]) -> None:
    with path.open() as f:
        rows = [Attempt(**json.loads(line)) for line in f]
    need([(r.rep,r.case) for r in rows] == [(i,k) for i in range(3) for k in VARIATIONS], "Missing run")
    for row in rows:
        inspect(row, runs)
    time = sum(r.total_ms for r in rows)
    speeds = [median(1000*r.tokens/r.total_ms for r in rows if r.case == k) for k in VARIATIONS]
    print(f"Counted {sum(r.correct for r in rows)}/{len(rows)} exact files, "
          f"{sum(r.mode=='base' for r in rows)} retries, "
          f"{median(speeds):.1f} median, {1000*sum(r.tokens for r in rows)/time:.1f} pooled tokens/s")


def run(engine: Path, models: Path) -> None:
    from tokenizers import Tokenizer
    cfg = Configuration(engine, models, 65536, 12, roll=2048)
    tok = Tokenizer.from_file(str(models / "tokenizer-compat/tokenizer.json"))
    jobs = cases("variations", tok, None, ())
    with resident(cfg.command()) as pipes:
        counters(pipes, cfg)
        prime = chat(tok, "Briefly explain the difference between a river delta and an estuary and give one example of each.")
        generate(pipes, "hybrid", list(prime), 96, cfg.window)
        for i in range(3):
            for job in jobs:
                lines = VARIATIONS[job.name].lines
                output = deliver(pipes, cfg, list(job.ids), job.limit, tok, Lines(lines))
                retry = output.chosen.elapsed_ms if output.mode == "base" else 0
                tokens = int(timings(output.chosen)["tokens"]) if output.valid else 0
                correct = output.valid and validate(job.name, output.text) is True
                row = Attempt(job.name, i, lines, digest(job.ids), digest(output.fast.ids), output.mode,
                              digest(output.chosen.ids), tokens, output.valid, correct, output.fast.elapsed_ms,
                              retry, output.total_ms)
                print(json.dumps(asdict(row)), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--compare", type=Path, nargs=2, metavar=("VARIATIONS", "COUNTED"))
    args = parser.parse_args()
    if args.compare:
        original, counted = args.compare
        report(counted, read(original, 3, [], None))
    elif args.engine and args.models:
        run(args.engine, args.models)
    else:
        parser.error("Supply --compare or both --engine and --models")


if __name__ == "__main__":
    main()
