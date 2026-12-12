"""Check the paired receipts and sum actual time for a complete workload."""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from audit import need


@dataclass(frozen=True, slots=True)
class Observation:
    suite: str
    case: str
    policy: str
    input: int
    prompt_hash: str
    id_hash: str
    passed: bool | None
    copied: int
    drafted: int
    tokens: int
    initial: int
    stopped: bool
    first_ms: float
    elapsed_ms: float
    decode_tps: float
    wall_tps: float

    def check(self) -> None:
        need(0 < self.tokens <= 512-int(self.stopped), "Invalid output count")
        need(self.stopped or self.tokens == 512, "Premature end")
        need(0 < self.initial <= self.tokens+int(self.stopped), "Bad initial block")
        need(0 < self.first_ms < self.elapsed_ms < math.inf, "Bad clock values")
        rest = 1000*max(self.tokens-self.initial, 0)/(self.elapsed_ms-self.first_ms)
        need(math.isclose(self.decode_tps, rest), "Invalid decode rate")
        need(math.isclose(self.wall_tps, self.tokens*1000/self.elapsed_ms), "Invalid request rate")
        need(0 <= self.copied <= min(self.drafted, self.tokens), "Invalid copy stats")
        need(self.passed is None or type(self.passed) is bool, "Bad grade")
        for h in (self.prompt_hash, self.id_hash):
            need(len(h) == 64 and set(h) <= set("0123456789abcdef"), "Bad SHA-256")


def read(path: Path) -> list[Observation]:
    with path.open() as handle:
        rows = [Observation(**json.loads(line)) for line in handle]
    need(len({v.suite for v in rows}) == 1, "Expected one suite")
    kind = rows[0].suite
    n = {"code": 164, "body": 164, "math": 200}[kind]
    need(len(rows) == n*2, "Incomplete dataset")
    ready = sum(v.passed is not None for v in rows)
    need(ready in ({n*2} if kind == "math" else {0, n*2}), "Incomplete grading")
    for i in range(n):
        x, y = rows[i*2:i*2+2]
        x.check()
        y.check()
        name = ("GSM8K/" if kind == "math" else "HumanEval/")+str(i)
        need(x.case == y.case == name, "Incorrect order")
        need((x.input, x.prompt_hash) == (y.input, y.prompt_hash), "Unpaired prompts")
        need((x.policy, y.policy) == ("base", "hybrid")[::1 if i%2 == 0 else -1], "Mode order")
        if x.id_hash == y.id_hash:
            need(x.passed == y.passed, "Same tokens received different grades")
    return rows


def report(rows: list[Observation], policy: str) -> None:
    chosen = [r for r in rows if r.policy == policy]
    duration = sum(r.elapsed_ms for r in chosen)
    span = sum(r.elapsed_ms-r.first_ms for r in chosen)
    total = sum(r.tokens for r in chosen)
    after = sum(max(0,r.tokens-r.initial) for r in chosen)
    first = median(r.first_ms for r in chosen)
    copied = sum(r.copied for r in chosen)
    score = "-" if rows[0].passed is None else sum(r.passed is True for r in chosen)
    print(f"{rows[0].suite:7} {policy:7} {total:7} {total-after:6} {copied:6} {first:8.1f} "
          f"{1000*after/span:8.1f} {1000*total/duration:8.1f} {score}/{len(chosen)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    print("suite   mode     tokens  first copied first_ms decode/s   wall/s pass")
    for path in args.files:
        rows = read(path)
        for mode in ("base", "hybrid"):
            report(rows, mode)
        base = [r for r in rows if r.policy == "base"]
        fast = [r for r in rows if r.policy == "hybrid"]
        pairs = list(zip(base, fast, strict=True))
        same = sum(x.id_hash == y.id_hash for x,y in pairs)
        wins = sum(x.passed is False and y.passed is True for x,y in pairs)
        losses = sum(x.passed is True and y.passed is False for x,y in pairs)
        print(f"  Same outputs {same}/{len(base)}. Passes gained {wins}, lost {losses}.")


if __name__ == "__main__":
    main()
