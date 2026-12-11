"""Compute per-prompt medians, total time throughput and exact parity from saved JSONL."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median


@dataclass(frozen=True, slots=True)
class Row:
    task: str
    mode: str
    repeat: int
    prompt: int
    tokens: int
    stop: bool
    wall_ms: float
    tps: float
    first_diff: int | None
    sha256: str
    parses: bool | None


def report(rows: list[Row]) -> None:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row.task].append(row)
    medians = [median(r.tps for r in group) for group in grouped.values()]
    same = sum(all(r.first_diff is None for r in group) for group in grouped.values())
    pooled = 1000 * sum(r.tokens for r in rows) / sum(r.wall_ms for r in rows)
    print(f"{rows[0].mode:9s}  median {median(medians):7.1f}  pooled {pooled:7.1f}  identical {same}/{len(grouped)}")


def summarize(path: Path) -> None:
    groups = defaultdict(list)
    with path.open() as file:
        for line in file:
            row = Row(**json.loads(line))
            groups[("fresh" if row.parses is None else "edit", row.mode)].append(row)
    for (group, _), rows in groups.items():
        print(path.name, group, end="  ")
        report(rows)


if __name__ == "__main__":
    for filename in sys.argv[1:]:
        summarize(Path(filename))
