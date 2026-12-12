"""Driver for the opt-in long-draft patch. Keep time to first token separate."""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Literal, TextIO

from .engine import STOPS, Proposal, Sample, command, generate, resident
from .expect import Expectation, matches

if TYPE_CHECKING:
    from tokenizers import Tokenizer

Pipes = tuple[TextIO, TextIO]


@dataclass(frozen=True, slots=True)
class Sampling:
    temperature: float
    seed: int | None = None
    kind: Literal["sampled"] = "sampled"


@dataclass(frozen=True, slots=True)
class Configuration:
    engine: Path
    models: Path
    window: int
    suffix: int
    roll: int = 0
    copy: int = 0
    reasoning: bool = False
    kv: Literal["bf16", "fp8"] = "bf16"
    sampling: Sampling | None = None

    def validate(self) -> None:
        if not all((128 <= self.window <= 131072, 4 <= self.suffix <= 16)):
            raise ValueError("Invalid context window or suffix length")
        if self.reasoning and any((self.copy, self.roll, self.sampling)):
            raise ValueError("Reasoning uses the upstream sampler without long drafts")
        if self.sampling and (self.copy or not self.roll):
            raise ValueError("Sampled long drafts require generation mode")

    def command(self) -> list[str]:
        self.validate()
        args = command(self.engine, self.models, self.suffix, self.window, self.kv)
        if self.reasoning or self.sampling:
            args.append("--allow-sampling")
        for name, size in (("--ish-roll", self.roll), ("--ish-copy", self.copy)):
            if size and not 32 <= size <= 4096:
                raise ValueError(f"{name} must be 32 through 4096")
            if size:
                args.extend((name, str(size)))
        return args


@dataclass(frozen=True, slots=True)
class Counters:
    blocks: int
    drafted: int
    accepted: int
    copied: int
    tape: int


def counters(pipes: Pipes, cfg: Configuration) -> Counters:
    sink, source = pipes
    print("ISH", file=sink, flush=True)
    fields = source.readline().split()
    expected = ["ISH", "1", *map(str, (cfg.roll, cfg.copy, cfg.window, cfg.suffix))]
    if len(fields) != 11 or fields[:6] != expected:
        raise RuntimeError("Unexpected engine configuration. Rebuild with roll.patch.")
    data = Counters(*map(int, fields[6:]))
    if not (0 <= data.copied <= data.accepted <= data.drafted and 0 <= data.blocks <= data.drafted):
        raise RuntimeError("Inconsistent engine counters")
    if data.tape not in (0, 1) or (data.copied and not cfg.copy):
        raise RuntimeError("Inconsistent source or state buffer")
    return data


def digest(ids: tuple[int, ...]) -> str:
    return sha256(",".join(map(str, ids)).encode()).hexdigest()


def divergence(a: tuple[int, ...], b: tuple[int, ...]) -> int | None:
    first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    if first is None and len(a) != len(b):
        return min(len(a), len(b))
    return first


def timings(sample: Sample) -> dict[str, int | float | bool]:
    stopped = sample.ids[-1] in STOPS
    count = len(sample.ids) - int(stopped)
    span = sample.elapsed_ms - sample.first_ms
    if not 0 < sample.first_ms < sample.elapsed_ms:
        raise ValueError("Invalid clock readings")
    return {"tokens": count, "initial": sample.initial, "stopped": stopped, "first_ms": sample.first_ms,
            "elapsed_ms": sample.elapsed_ms, "decode_tps": 1000*max(count-sample.initial, 0)/span,
            "wall_tps": 1000*count/sample.elapsed_ms}


def validate(ids: list[int], limit: int, window: int) -> None:
    if not ids or limit <= 0 or len(ids) + limit > window - 16:
        raise ValueError(f"Need {len(ids)} input + {limit} output + 16 reserved positions in {window}")


@dataclass(frozen=True, slots=True)
class Delivery:
    fast: Sample
    chosen: Sample
    stats: Counters
    mode: Literal["hybrid", "base", "nospec"]
    text: str
    valid: bool
    total_ms: float


def select_mode(fast: Sample, text: str, rule: Expectation | None, check: bool) -> Literal["hybrid", "base", "nospec"]:
    if check:
        return "nospec"
    if rule and (fast.ids[-1] not in STOPS or not matches(rule, text)):
        return "base"
    return "hybrid"


def deliver(pipes: Pipes, cfg: Configuration, ids: list[int], limit: int, tok: Tokenizer,
            rule: Expectation | None = None, *, check: bool = False, propose: Proposal | None = None) -> Delivery:
    """If requested, count rows before releasing the result. At most one retry."""
    start = perf_counter()
    sampling = cfg.sampling or Sampling(0)
    fast = generate(pipes, "hybrid", ids, limit, cfg.window, propose=propose,
                    temperature=sampling.temperature, seed=sampling.seed)
    info = counters(pipes, cfg)
    text = tok.decode(list(fast.ids))
    mode = select_mode(fast, text, rule, check)
    chosen = fast
    if mode != "hybrid":
        chosen = generate(pipes, mode, ids, limit, cfg.window, temperature=sampling.temperature, seed=sampling.seed)
        text = tok.decode(list(chosen.ids))
    valid = rule is None or (chosen.ids[-1] in STOPS and matches(rule, text))
    return Delivery(fast, chosen, info, mode, text, valid, (perf_counter()-start)*1000)


def print_metrics(cfg: Configuration, inputs: int, run: Delivery, check: bool, rule: Expectation | None) -> None:
    fast, chosen = run.fast, run.chosen
    count = len(chosen.ids)-int(chosen.ids[-1] in STOPS)
    report = {"input": inputs, "kv": cfg.kv, "window": cfg.window, **timings(fast), **asdict(run.stats),
              "fast_sha256": digest(fast.ids), "greedy_match": fast.ids == chosen.ids if check else None,
              "greedy_ms": chosen.elapsed_ms if check else None, "selected": run.mode,
              "total_ms": run.total_ms, "delivered_tps": 1000*count/run.total_ms if run.valid else 0,
              "expectation_met": run.valid if rule else None, "returned_sha256": digest(chosen.ids) if run.valid else None}
    if cfg.sampling:
        report.update(temperature=cfg.sampling.temperature, seed=cfg.sampling.seed)
    print(json.dumps(report), file=sys.stderr)


def complete(cfg: Configuration, ids: list[int], limit: int, tok: Tokenizer, check: bool,
             propose: Proposal | None = None, rule: Expectation | None = None) -> None:
    validate(ids, limit, cfg.window)
    with resident(cfg.command()) as pipes:
        counters(pipes, cfg)
        run = deliver(pipes, cfg, ids, limit, tok, rule, check=check, propose=propose)
    print_metrics(cfg, len(ids), run, check, rule)
    if not run.valid:
        raise SystemExit("No output returned. The final response failed the requested count or was truncated.")
    if check and run.chosen.ids != run.fast.ids:
        print("Output differed. Returning the greedy result.", file=sys.stderr)
    print(run.text, end="", flush=True)
    if run.chosen.ids[-1] not in STOPS:
        raise SystemExit("Output truncated. Increase --limit within the context budget.")
