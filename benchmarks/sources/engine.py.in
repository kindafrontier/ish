"""One resident qwen4_fast process. Measure each request from the client side."""
from __future__ import annotations

import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import TextIO

STOPS = (248044, 248046)
MODES = ("nospec", "dflash2", "hybrid")


@dataclass(frozen=True, slots=True)
class Sample:
    ids: tuple[int, ...]
    decode_tps: float
    accepted: float
    first_ms: float
    elapsed_ms: float


def command(engine: Path, models: Path, suffix: int) -> list[str]:
    root = models / "nvfp4"
    return [
        str(engine.resolve()), "--model", str(root / "qwen4_gpu.q4b"),
        "--dflash", str(root / "dflash2.q4b"), "--ple-dir", str(root / "ple_fp8"),
        "--fp4", "--kv", "bf16", "--max-seq", "4096", "--mode", "hybrid",
        "--suffix-n", str(suffix), "--serve-stdin", "--ids", "248044", "--quiet",
    ]


def ready(source: TextIO) -> None:
    for line in source:
        if line.strip() == "READY":
            return
    raise RuntimeError("Engine exited before READY")


def shutdown(process: subprocess.Popen[str]) -> None:
    assert process.stdin
    process.stdin.close()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


@contextmanager
def resident(args: list[str]) -> Iterator[tuple[TextIO, TextIO]]:
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as process:
        assert process.stdin and process.stdout
        try:
            ready(process.stdout)
            yield process.stdin, process.stdout
        finally:
            shutdown(process)


def done(line: str, ids: list[int], first: float | None, start: float, limit: int) -> Sample:
    _, count, _, tps, accepted = line.split()
    if first is None or int(count) != len(ids) or len(ids) > limit:
        raise RuntimeError("Inconsistent engine output")
    return Sample(tuple(ids), float(tps), float(accepted),
                  (first - start) * 1000, (perf_counter() - start) * 1000)


def generate(pipes: tuple[TextIO, TextIO], mode: str, prompt: list[int], limit: int) -> Sample:
    if not all((mode in MODES, prompt, limit > 0, len(prompt) + limit <= 4080)):
        raise ValueError("Invalid mode or prompt + output exceeds 4080 tokens")
    sink, source = pipes
    request = f"GEN {mode} {limit} 248044,248046 " + ",".join(map(str, prompt))
    start = perf_counter()
    print(request, file=sink, flush=True)
    ids: list[int] = []
    first = None
    for line in source:
        if line.startswith("T "):
            first = first or perf_counter()
            ids.extend(map(int, line[2:].split(",")))
        elif line.startswith("DONE "):
            return done(line, ids, first, start, limit)
        else:
            raise RuntimeError("Unexpected engine response")
    raise RuntimeError("Engine exited during generation")
