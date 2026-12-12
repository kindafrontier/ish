"""Recompute source checks, parity and timing from receipts without a GPU."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING

from cases import ORIGINALS, cases, validate
from patterns import MESSAGES
from transforms import CONVERSIONS
from variations import VARIATIONS
from catalog import DEPTHS
from ish.engine import STOPS
from ish.rolling import digest

if TYPE_CHECKING:
    from tokenizers import Tokenizer


@dataclass(frozen=True, slots=True)
class Row:
    suite: str
    case: str
    policy: str
    rep: int
    window: int
    suffix: int
    roll: int
    copy: int
    input: int
    prompt_hash: str
    limit: int
    id_hash: str
    first_diff: int | None
    valid: bool | None
    tokens: int
    stopped: bool
    first_ms: float
    elapsed_ms: float
    decode_tps: float
    wall_tps: float
    blocks: int
    drafted: int
    accepted: int
    copied: int
    tape: int
    ids: list[int] | None = None
    answer: str | None = None
    initial: int = 1
    kv: str = "bf16"

    def identity(self) -> tuple[str, int, int, int, int, int, int, str]:
        return self.prompt_hash, self.input, self.limit, self.window, self.suffix, self.roll, self.copy, self.kv


def need(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def durations(row: Row) -> None:
    need(0 < row.first_ms < row.elapsed_ms < math.inf, "Bad clock readings")
    need(0 < row.input <= row.window-row.limit-16, "Invalid context")
    need(0 < row.tokens <= row.limit - int(row.stopped), "Invalid length")
    need(len(row.prompt_hash) == 64 and set(row.prompt_hash) <= set("0123456789abcdef"), "Bad input hash")
    need(1 <= row.initial <= row.tokens+int(row.stopped), "Invalid first chunk")
    decode = 1000*max(row.tokens-row.initial, 0)/(row.elapsed_ms-row.first_ms)
    need(math.isclose(decode, row.decode_tps), "Decode speed mismatch")
    need(math.isclose(1000*row.tokens/row.elapsed_ms, row.wall_tps), "Wall speed mismatch")
    need(0 <= row.copied <= row.accepted <= row.drafted, "Impossible acceptance")
    need(0 <= row.blocks <= row.drafted, "Impossible block count")
    need(row.accepted + row.blocks <= row.tokens+int(row.stopped)-1, "Too many accepted IDs")
    need(row.kv in ("bf16", "fp8"), "Unknown KV cache precision")
    need(row.tape in (0, 1), "Bad state buffer flag")


def policy(row: Row) -> None:
    expected = (7, 0, 512) if row.suite == "edit" else (12, 2048, 0)
    need((row.suffix, row.roll, row.copy) == expected, "Unexpected configuration")
    if row.policy != "hybrid":
        need(row.blocks == row.drafted == 0, "Reference used wide proposals")
    if row.suite == "edit":
        need(row.copied == row.accepted, "Unexpected pattern reuse")
    else:
        need(row.copied == 0, "Unexpected wide prompt reuse")


def proof(row: Row, tok: Tokenizer | None) -> tuple[tuple[int, ...], str]:
    if not row.ids or row.answer is None:
        raise ValueError("Missing token evidence")
    ids = tuple(row.ids)
    need(all(type(i) is int and 0 <= i < 248320 for i in ids), "Bad token")
    need(digest(ids) == row.id_hash, "Token digest mismatch")
    need(not any(i in STOPS for i in ids[:-1]), "Early stop token")
    if tok is not None:
        decoded = tok.decode(list(ids), skip_special_tokens=True)
        need(decoded == row.answer, "Decoded output differs")
    return ids, row.answer


def compare(row: Row, reference: tuple[int, ...], ids: tuple[int, ...], answer: str) -> None:
    need(row.stopped == (ids[-1] in STOPS), "Inconsistent stop flag")
    need(row.tokens == len(ids)-int(row.stopped), "Inconsistent length")
    need(row.stopped or row.tokens == row.limit, "Premature end")
    first = next((i for i, pair in enumerate(zip(ids, reference)) if pair[0] != pair[1]), None)
    if first is None and len(ids) != len(reference):
        first = min(len(ids), len(reference))
    need(first == row.first_diff, "False parity result")
    need(validate(row.case, answer) is row.valid, "Invalid task score")


def check(rows: list[Row], repeats: int, tok: Tokenizer | None) -> None:
    order = [("nospec", -1)]
    for i in range(repeats):
        modes = ("base", "hybrid") if i % 2 == 0 else ("hybrid", "base")
        order.extend((mode, i) for mode in modes)
    need([(r.policy, r.rep) for r in rows] == order, "Missing, duplicate or reordered run")
    need(len({r.identity() for r in rows}) == 1, "Different prompts or settings in pair")
    saved: dict[str, tuple[tuple[int, ...], str]] = {}
    for r in rows:
        durations(r)
        policy(r)
        if r.ids is not None:
            need(r.id_hash not in saved, "Duplicate evidence")
            saved[r.id_hash] = proof(r, tok)
        else:
            need(r.answer is None, "Unpaired answer")
        need(r.id_hash in saved, "Missing reference")
        compare(r, saved[rows[0].id_hash][0], *saved[r.id_hash])


def expected(name: str, contexts: list[int]) -> set[str]:
    cases = {
        "pattern": {"struct", *MESSAGES},
        "plain": {"cache", "water", "logic", "sql"},
        "edit": set(ORIGINALS),
        "table": set(CONVERSIONS),
        "variations": set(VARIATIONS),
        "catalog": {f"catalog-{d}-{n}" for d in DEPTHS for n in contexts},
        "padded": {f"struct-{n}" for n in contexts},
        "context": {f"{k}-{n}" for n in contexts for k in ("css", "route", "sqlrows")},
        "mixed": {f"{k}-{n}" for n in contexts for k in ("prose", "conv", "code", "structured")},
    }
    return cases[name]


def audit_prompts(rows: list[Row], tok: Tokenizer, contexts: list[int], asset: Path | None) -> None:
    jobs = cases(rows[0].suite, tok, asset, tuple(contexts))
    actual = {(r.case, r.input, r.prompt_hash, r.limit) for r in rows}
    prompts = {(job.name, len(job.ids), digest(job.ids), job.limit) for job in jobs}
    need(actual == prompts, "Prompt, token count or output limit differs from the supplied suite")


def read(path: Path, repeats: int, contexts: list[int], tok: Tokenizer | None) -> list[Row]:
    with path.open() as stream:
        rows = [Row(**json.loads(line)) for line in stream]
    need(len({r.suite for r in rows}) == 1, "Require one complete suite per file")
    need(len({(r.kv, r.window) for r in rows}) == 1, "Inconsistent cache precision or window")
    by_case: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        by_case[row.case].append(row)
    need(set(by_case) == expected(rows[0].suite, contexts), "Wrong case set")
    for group in by_case.values():
        check(group, repeats, tok)
    return rows


def summary(rows: list[Row]) -> str:
    metrics = ("first_ms", "elapsed_ms", "decode_tps", "wall_tps")
    names = sorted({r.case for r in rows})
    def metric(field: str) -> float:
        return median(median(getattr(r, field) for r in rows if r.case == k) for k in names)
    values = " ".join(f"{metric(key):8.1f}" for key in metrics)
    pooled = 1000 * sum(r.tokens for r in rows) / sum(r.elapsed_ms for r in rows)
    match = sum(r.first_diff is None for r in rows)
    correct = sum(r.valid is True for r in rows)
    judged = sum(r.valid is not None for r in rows)
    return f"{values} {pooled:8.1f} {match}/{len(rows)} {correct}/{judged}"


def report(rows: list[Row], title: str, select: str = "") -> None:
    for mode in ("nospec", "base", "hybrid"):
        selected = [r for r in rows if r.policy == mode and (not select or r.case == select)]
        print(f"{title:15} {mode:7}", summary(selected))


def options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--contexts", type=int, nargs="+", default=[1024, 4096, 8192, 16384, 32768])
    parser.add_argument("--tokenizer", type=Path, help="Also verify the included text against token IDs")
    parser.add_argument("--inputs", action="store_true", help="Rebuild prompts and verify token counts, hashes and limits")
    parser.add_argument("--asset", type=Path, help="Use with --inputs for the pattern or context suite")
    cli = parser.parse_args()
    if cli.inputs and not cli.tokenizer:
        parser.error("--inputs requires --tokenizer")
    need(cli.repeat >= 1, "Need at least one repeat")
    return cli


def main() -> None:
    cli = options()
    tok = None
    if cli.tokenizer:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(cli.tokenizer))
    print("case            mode     first_ms elapsed_ms decode/s   wall/s   pool/s  same passed")
    for path in cli.files:
        rows = read(path, cli.repeat, cli.contexts, tok)
        if cli.inputs:
            audit_prompts(rows, tok, cli.contexts, cli.asset)
        for case in dict.fromkeys(r.case for r in rows):
            report(rows, case, case)
        if rows[0].suite in ("context", "mixed", "catalog"):
            for size in cli.contexts:
                report([r for r in rows if r.case.endswith(f"-{size}")], f"input-{size}")
        report(rows, "overall")


if __name__ == "__main__":
    main()
