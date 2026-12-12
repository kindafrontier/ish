"""Optional standalone-LF stop policy. A valid line count does not imply correct content."""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from time import perf_counter
from typing import TYPE_CHECKING

from .engine import STOPS, Sample, receive, resident
from .expect import Lines, matches
from .rolling import Configuration, Counters, Pipes, counters, digest, timings, validate

if TYPE_CHECKING:
    from tokenizers import Tokenizer


@dataclass(frozen=True, slots=True)
class File:
    sample: Sample
    stats: Counters
    extended: int
    closed: int
    text: str
    delivered: bool
    total_ms: float


def constraints(pipes: Pipes, required: int) -> tuple[int, int]:
    print("LINES", file=pipes[0], flush=True)
    fields = pipes[1].readline().split()
    if len(fields) != 4 or fields[:2] != ["LINES", str(required)]:
        raise RuntimeError("Missing line counters. Build with --with-lines and use engine/ish_lines.")
    extended, closed = map(int, fields[2:])
    if not 0 <= extended <= max(0, required-3) or closed not in (0, 1):
        raise RuntimeError("Invalid line counters")
    return extended, closed


def generate_file(pipes: Pipes, cfg: Configuration, ids: list[int], limit: int,
                  tok: Tokenizer, required: int) -> File:
    validate(ids, limit, cfg.window)
    if not all((3 <= required <= limit, cfg.roll, not cfg.copy, not cfg.sampling, not cfg.reasoning)):
        raise ValueError("Supply a line count from 3 to the token limit with a greedy prompt")
    start = perf_counter()
    request = f"GEN_L {required} hybrid {limit} 248044,248046 " + ",".join(map(str, ids))
    sent = perf_counter()
    print(request, file=pipes[0], flush=True)
    sample = receive(pipes, sent, limit, None, None)
    stats = counters(pipes, cfg)
    extended, closed = constraints(pipes, required)
    text = tok.decode(list(sample.ids))
    delivered = sample.ids[-1] in STOPS and matches(Lines(required), text)
    return File(sample, stats, extended, closed, text, delivered, 1000*(perf_counter()-start))


def complete_file(cfg: Configuration, ids: list[int], limit: int, tok: Tokenizer, required: int) -> None:
    with resident(cfg.command()) as pipes:
        counters(pipes, cfg)
        constraints(pipes, 0)
        run = generate_file(pipes, cfg, ids, limit, tok, required)
    report = {"input":len(ids), "kv":cfg.kv, "window":cfg.window, "required":required,
              "extended":run.extended, "closed":run.closed, "selected":"constrained",
              "delivered":run.delivered, "total_ms":run.total_ms, **asdict(run.stats), **timings(run.sample),
              "returned_sha256":digest(run.sample.ids) if run.delivered else None}
    print(json.dumps(report), file=sys.stderr)
    if not run.delivered:
        raise SystemExit("No output returned. The constrained response failed the count or was truncated.")
    print(run.text, end="", flush=True)
