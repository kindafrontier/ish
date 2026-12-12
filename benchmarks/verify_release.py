"""Read the RTX 5090 evidence and recompute the release comparisons without an engine."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING

import accuracy_report
import counted
import line_budget
import sampled
import sample_blocks
import stream_trace
from audit import Row, audit_prompts, need, read, summary
from ish.rolling import digest

if TYPE_CHECKING:
    from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
SHORT = (1024, 4096, 8192, 16384, 32768)
FAR = (65536, 114688)
CATALOG = (8192, 32768, *FAR)


@dataclass(frozen=True, slots=True)
class Suite:
    file: str
    repeats: int = 5
    lengths: tuple[int, ...] = ()
    asset: str = ""
    window: int = 65536
    kv: str = "bf16"
    upstream: bool = True


SUITES = (
    Suite("pattern", asset="bench/struct.ids"), Suite("plain"), Suite("edit"), Suite("table"),
    Suite("variations", 3),
    Suite("catalog", 3, CATALOG, window=131072, upstream=False),
    Suite("catalog-fp8", 3, CATALOG, window=131072, kv="fp8", upstream=False),
    Suite("context", 3, SHORT, "recipe.txt", upstream=False),
    Suite("far", 1, FAR, "recipe.txt", 131072, upstream=False),
    Suite("mixed", 3, SHORT, "recipe.txt", upstream=False),
    Suite("mixedfar", 1, FAR, "recipe.txt", 131072, upstream=False),
    Suite("padded", 3, SHORT+FAR, ".", 131072),
    Suite("fp8", 3, SHORT[-2:]+FAR, ".", 131072, "fp8", upstream=False),
)


@dataclass(frozen=True, slots=True)
class Control:
    case: str
    input: int
    prompt_hash: str
    id_hash: str
    match: bool
    tokens: int
    initial: int
    stopped: bool
    first_ms: float
    elapsed_ms: float
    decode_tps: float
    wall_tps: float


def external(rows: list[Row], source: Path) -> None:
    with source.open() as stream:
        controls = [Control(**json.loads(line)) for line in stream]
    names = list(dict.fromkeys(r.case for r in rows))
    need([r.case for r in controls] == names, "Missing or reordered upstream evidence")
    for c in controls:
        grouped = [r for r in rows if r.case == c.case and r.policy == "base"]
        paired = {(r.input,r.prompt_hash,r.id_hash,r.tokens,r.initial,r.stopped) for r in grouped}
        actual = (c.input,c.prompt_hash,c.id_hash,c.tokens,c.initial,c.stopped)
        need(c.match is True and paired == {actual}, "Upstream mismatch on " + c.case)
        need(0 < c.first_ms < c.elapsed_ms and isfinite(c.elapsed_ms), "Invalid upstream time")
        need(isclose(c.tokens*1000/c.elapsed_ms, c.wall_tps), "Upstream throughput mismatch")
        decode = 1000*max(0,c.tokens-c.initial)/(c.elapsed_ms-c.first_ms)
        need(isclose(decode, c.decode_tps), "Upstream decode time mismatch")


@dataclass(frozen=True, slots=True)
class Request:
    prompt: int
    output: int
    first_ms: float | None
    fragments: int
    rep: int
    stream: bool
    elapsed_ms: float
    wall_tps: float
    sha256: str


def check_request(r: Request, expected: str, tokens: int) -> None:
    need(r.sha256 == expected, "Chat text differs from the JSON reference")
    need(r.output == tokens+1 and r.prompt == 109, "Chat template count changed")
    need(0 < r.elapsed_ms < float("inf"), "Bad request time")
    need(isclose(r.wall_tps, tokens*1000/r.elapsed_ms), "Wrong chat rate")
    if r.stream:
        need(0 < (r.first_ms or 0) < r.elapsed_ms and r.fragments > 1, "Bad stream")
    else:
        need(r.first_ms is None and r.fragments == 1, "Unexpected stream")


def chat(path: Path, reference: Row) -> None:
    need(bool(reference.answer), "Missing reference answer")
    expected = sha256((reference.answer or "").encode()).hexdigest()
    with path.open() as f:
        rows = [Request(**json.loads(line)) for line in f]
    order = [(n, s) for n in range(5) for s in (False, True)[::1 if n%2 == 0 else -1]]
    need([(r.rep, r.stream) for r in rows] == order, "Wrong HTTP request order")
    for r in rows:
        check_request(r, expected, reference.tokens)
    for stream, mode in ((False,"json"), (True,"sse")):
        times = [r.elapsed_ms for r in rows if r.stream is stream]
        print(f"Chat {mode} median {median(times):.1f} ms, first request {times[0]:.1f} ms.")


def verify(directory: Path, suite: Suite, tok: Tokenizer | None, assets: Path) -> None:
    sizes = list(suite.lengths)
    rows = read(directory / f"{suite.file}.jsonl", suite.repeats, sizes, tok)
    expected = {"far":"context", "mixedfar":"mixed", "fp8":"padded", "catalog-fp8":"catalog"}.get(suite.file, suite.file)
    need(rows[0].suite == expected, "Incorrect suite name")
    need((rows[0].window, rows[0].kv) == (suite.window,suite.kv), "Wrong window or cache")
    if tok is not None:
        audit_prompts(rows, tok, sizes, assets / suite.asset)
    if suite.upstream:
        external(rows, directory / f"stock-{suite.file}.jsonl")
    additional_checks(directory, suite, rows, tok)
    for mode in ("base","hybrid"):
        print(f"{suite.file:15} {mode:7}", summary([r for r in rows if r.policy == mode]))


def additional_checks(directory: Path, suite: Suite, rows: list[Row], tok: Tokenizer | None) -> None:
    if rows[0].suite == "catalog":
        line_budget.report(directory / (suite.file.replace("catalog", "constrained") + ".jsonl"), rows, tok)
    if suite.file == "variations":
        counted.report(directory / "counted.jsonl", rows)
    if suite.file == "pattern":
        chat(directory / "chat.jsonl", rows[0])
        stream_trace.report(directory / "trace.jsonl", rows)
        for mode in ("base","hybrid"):
            print(f"{'struct':15} {mode:7}", summary([r for r in rows if r.case == "struct" and r.policy == mode]))


def verify_quality(name: str, receipts: Path, tok: Tokenizer | None, assets: Path) -> None:
    rows = accuracy_report.read(receipts / f"{name}.jsonl")
    need(rows[0].suite == name, "Wrong accuracy suite")
    need(all(r.passed is not None for r in rows), "Expected grades")
    if tok is not None:
        from accuracy import tasks
        source = "math.jsonl" if name == "math" else "code.jsonl.gz"
        jobs = tasks(name, tok, assets / source)
        expected = [(j.name, len(j.ids), digest(j.ids)) for j in jobs]
        actual = [(r.case, r.input, r.prompt_hash) for r in rows[::2]]
        need(actual == expected, "Quality prompt or tokenizer changed")
    for policy in ("base", "hybrid"):
        accuracy_report.report(rows, policy)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipts", type=Path, default=HERE / "rtx5090")
    parser.add_argument("--assets", type=Path, default=Path("fixtures"))
    parser.add_argument("--tokenizer", type=Path, help="Also reconstruct text, input IDs and limits")
    args = parser.parse_args()
    tok = None
    if args.tokenizer:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(args.tokenizer))
    print("suite           mode     first_ms elapsed_ms decode/s   wall/s   pool/s  same passed")
    for suite in SUITES:
        verify(args.receipts, suite, tok, args.assets)
    for name in ("sampled", "sampled-blocks"):
        print(f"Upstream vs {name}")
        sampled.compare(args.receipts / "sampled-stock.jsonl", args.receipts / f"{name}.jsonl",
                        args.assets / "bench" if tok else None)
    sample_blocks.report(args.receipts / "sample-blocks.jsonl", tok, args.assets / "bench/struct.ids")
    print("suite   mode     tokens  first copied first_ms decode/s   wall/s pass")
    for name in ("code", "body", "math"):
        verify_quality(name, args.receipts, tok, args.assets)


if __name__ == "__main__":
    main()
