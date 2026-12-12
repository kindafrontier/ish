"""Inject wrong proposals at known offsets to test rollback. This is a correctness test only."""
from __future__ import annotations

import argparse
from pathlib import Path

from audit import need
from cases import STRUCT, checked
from ish.engine import generate, resident
from ish.rolling import Configuration, Pipes, counters


def reject(pipes: Pipes, cfg: Configuration, prompt: list[int], target: tuple[int, ...], offset: int) -> None:
    def corrupt(seen: tuple[int, ...], cap: int) -> tuple[int, ...] | None:
        if len(seen) > 1:
            return None
        draft = list(target[1:1+cap])
        wrong = 248046 if offset % 2 else 13
        draft[offset] = 16 if wrong == draft[offset] else wrong
        return tuple(draft)

    sample = generate(pipes, "hybrid", prompt, 260, cfg.window, propose=corrupt)
    info = counters(pipes, cfg)
    need(info.accepted == offset, f"Wrong prefix accepted at {offset}")
    need(sample.ids == target, f"Recovery failed after {offset}")
    print(f"{cfg.kv} rejected at {offset}, exact recovery", flush=True)


def invalid(pipes: Pipes, cfg: Configuration, prompt: list[int]) -> None:
    def bad_id(_: tuple[int, ...], n: int) -> tuple[int, ...]:
        return (-1,) * n
    try:
        generate(pipes, "hybrid", prompt, 260, cfg.window, propose=bad_id)
    except ValueError:
        return
    raise AssertionError("Bad proposal accepted")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=Path("engine/ish_fast"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--asset", type=Path, default=Path("fixtures/bench/struct.ids"))
    parser.add_argument("--kv", choices=["bf16","fp8"], default="bf16")
    args = parser.parse_args()
    cfg = Configuration(args.engine, args.models, 65536, 12, roll=2048, kv=args.kv)
    prompt = list(map(int, checked(args.asset, STRUCT).strip().split(",")))
    with resident(cfg.command()) as pipes:
        counters(pipes, cfg)
        target = generate(pipes, "nospec", prompt, 260, cfg.window)
        need(len(target.ids) == 260, "Unexpected short reference")
        for offset in (0, 1, 2, 3, 7, 30, 31, 32, 63, 97, 127, 202, 253):
            reject(pipes, cfg, prompt, target.ids, offset)
        invalid(pipes, cfg, prompt)
        same = generate(pipes, "base", prompt, 260, cfg.window).ids == target.ids
        need(same, "Could not reuse the engine")
    print("Verified rejection, recovery and engine reuse")


if __name__ == "__main__":
    main()
