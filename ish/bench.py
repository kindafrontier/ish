"""Recompute a paired result or compare two budget policies against a local endpoint."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from math import ceil, comb
from pathlib import Path
from statistics import median

from .finish import Endpoint, options
from .verify import normalize


@dataclass(frozen=True, slots=True)
class Arm:
    scores: str
    inputs: int
    outputs: int


@dataclass(frozen=True, slots=True)
class Pair:
    total: int
    before: int
    after: int
    wins: int
    losses: int
    p_two_sided: float
    extra_input: int
    extra_output: int


def compare(before: Arm, after: Arm) -> Pair:
    if not before.scores or set(before.scores + after.scores) - {"0", "1"}:
        raise ValueError("Expected nonempty binary score strings")
    pairs = list(zip(before.scores, after.scores, strict=True))
    wins, losses = pairs.count(("0", "1")), pairs.count(("1", "0"))
    n = wins + losses
    p = 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / (1 << n)
    return Pair(len(pairs), before.scores.count("1"), after.scores.count("1"),
                wins, losses, min(1.0, p), after.inputs - before.inputs, after.outputs - before.outputs)


@dataclass(frozen=True, slots=True)
class Run:
    arm: Arm
    p50_seconds: float
    p95_seconds: float
    blanks: int
    retries: int


def evaluate(endpoint: Endpoint, suite: dict[str, str]) -> Run:
    results = [endpoint.ask(prompt) for prompt in suite]
    times = sorted(r.seconds for r in results)
    scores = "".join("1" if r.text and normalize(r.text) == normalize(gold) else "0"
                     for r, gold in zip(results, suite.values(), strict=True))
    arm = Arm(scores, sum(r.inputs for r in results), sum(r.outputs for r in results))
    return Run(arm, median(times), times[ceil(0.95 * len(times)) - 1],
               sum(not r.text for r in results), sum(r.retried for r in results))


def main() -> None:
    parser = options()
    parser.add_argument("suite", type=Path)
    args = parser.parse_args()
    data = json.loads(args.suite.read_text())
    if args.model == "replay":
        after = Arm(**data["finish"])
        for key in ("standard", "start", "continue", "close"):
            print(json.dumps({"control": key, **asdict(compare(Arm(**data[key]), after))}))
        return
    if not isinstance(data, dict) or not data or not all(isinstance(v, str) and v for v in data.values()):
        parser.error("Expected a JSON object mapping prompts to short gold answers")
    endpoint = Endpoint(args.base, args.model, args.budget, args.reserve)
    standard = evaluate(replace(endpoint, reserve=0), data)
    finish = evaluate(endpoint, data)
    print(json.dumps({"standard": asdict(standard), "finish": asdict(finish),
                      "paired": asdict(compare(standard.arm, finish.arm))}))
