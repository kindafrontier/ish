"""Capture the actual output chunks for the public structured prompt without timing text rendering."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import perf_counter

from audit import Row, need
from ish.engine import generate, resident
from ish.rolling import Configuration, Pipes, counters, digest, timings


@dataclass(frozen=True, slots=True)
class Trace:
    mode: str
    input: int
    prompt_hash: str
    id_hash: str
    tokens: int
    elapsed_ms: float
    blocks: int
    drafted: int
    accepted: int
    times_ms: list[float]
    chunks: list[int]


def capture(pipes: Pipes, cfg: Configuration, ids: list[int], mode: str) -> Trace:
    stamps = []
    chunks = []

    def event(part: tuple[int, ...]) -> None:
        stamps.append(perf_counter())
        chunks.append(len(part))

    result = generate(pipes, mode, ids, 8192, cfg.window, callback=event)
    stats = counters(pipes, cfg)
    offsets = [result.first_ms+1000*(t-stamps[0]) for t in stamps]
    return Trace(mode, len(ids), digest(tuple(ids)), digest(result.ids), int(timings(result)["tokens"]),
                 result.elapsed_ms, stats.blocks, stats.drafted, stats.accepted, offsets, chunks)


def run(engine: Path, models: Path, asset: Path) -> None:
    from cases import STRUCT, checked
    cfg = Configuration(engine, models, 65536, 12, roll=2048)
    ids = list(map(int, checked(asset, STRUCT).strip().split(",")))
    with resident(cfg.command()) as pipes:
        counters(pipes, cfg)
        generate(pipes, "hybrid", ids[:50], 64, cfg.window)
        for mode in ("base", "hybrid"):
            print(json.dumps(asdict(capture(pipes, cfg, ids, mode))), flush=True)


def verify(trace: Trace, ref: Row) -> None:
    need((trace.input, trace.prompt_hash) == (ref.input, ref.prompt_hash), "Trace input changed")
    need((trace.tokens, trace.id_hash) == (ref.tokens, ref.id_hash), "Trace output changed")
    need(len(trace.times_ms) == len(trace.chunks) > 0, "Missing samples")
    need(all(type(n) is int and n > 0 for n in trace.chunks), "Invalid chunk size")
    need(sum(trace.chunks) == ref.tokens+1, "Missing emitted tokens")
    clock = [0.0, *trace.times_ms, trace.elapsed_ms, float("inf")]
    need(all(a < b for a,b in zip(clock,clock[1:])), "Invalid chunk times")
    wide = [n-1 for n in trace.chunks if n > 8]
    need((len(wide), sum(wide)) == (trace.blocks, trace.accepted), "Inconsistent wide blocks")
    need((trace.blocks, trace.drafted, trace.accepted) == (ref.blocks, ref.drafted, ref.accepted),
         "Trace counters differ from the measured workload")


def report(path: Path, rows: list[Row]) -> None:
    with path.open() as f:
        trials = [Trace(**json.loads(x)) for x in f]
    need([r.mode for r in trials] == ["base","hybrid"], "Expected one trace per mode")
    for trial in trials:
        ref = next(r for r in rows if r.case == "struct" and r.policy == trial.mode)
        verify(trial, ref)
        print(f"{trial.mode:7} {len(trial.chunks)} chunks, {trial.accepted} long-draft tokens "
              f"in {trial.blocks} blocks, {trial.elapsed_ms:.1f} ms including callbacks")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=Path("engine/ish_fast"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--asset", type=Path, default=Path("fixtures/bench/struct.ids"))
    args = parser.parse_args()
    run(args.engine, args.models, args.asset)


if __name__ == "__main__":
    main()
