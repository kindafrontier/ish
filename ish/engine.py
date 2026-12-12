"""One resident qwen4_fast process. Measure each request from the client side."""
from __future__ import annotations

import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from secrets import randbits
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
    initial: int = 1


def command(engine: Path, models: Path, suffix: int, window: int = 4096, kv: str = "bf16") -> list[str]:
    if kv not in ("bf16", "fp8"):
        raise ValueError("Unsupported KV precision")
    root = models / "nvfp4"
    return [
        str(engine.resolve()), "--model", str(root / "qwen4_gpu.q4b"),
        "--dflash", str(root / "dflash2.q4b"), "--ple-dir", str(root / "ple_fp8"),
        "--fp4", "--kv", kv, "--max-seq", str(window), "--mode", "hybrid",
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


def done(line: str, ids: list[int], first: float | None, start: float, limit: int, initial: int) -> Sample:
    _, count, _, tps, accepted = line.split()
    if first is None or int(count) != len(ids) or len(ids) > limit:
        raise RuntimeError("Inconsistent engine output")
    return Sample(tuple(ids), float(tps), float(accepted),
                  (first - start) * 1000, (perf_counter() - start) * 1000, initial)


Consumer = Callable[[tuple[int, ...]], None]


def notify(callback: Consumer | None, chunk: tuple[int, ...], error: Exception | None) -> Exception | None:
    # Finish consuming this request even if a streaming client disconnects.
    if callback is None or error is not None:
        return error
    try:
        callback(chunk)
    except Exception as exc:
        return exc
    return None


Proposal = Callable[[tuple[int, ...], int], tuple[int, ...] | None]


def encode_draft(guess: tuple[int, ...] | None, cap: int) -> str:
    if guess is None:
        return "-"
    if len(guess) > cap or any(type(i) is not int or not 0 <= i < 248320 for i in guess):
        raise ValueError("Invalid proposed tokens")
    return " ".join(map(str, guess))


def send_draft(sink: TextIO, line: str, ids: list[int], propose: Proposal | None,
               failure: Exception | None) -> Exception | None:
    try:
        cap = int(line[2:])
        if propose is None or not 0 < cap < 4096:
            raise RuntimeError("Unexpected proposal request")
        guess = propose(tuple(ids), cap) if failure is None else None
        response = encode_draft(guess, cap)
    except Exception as exc:
        response, failure = "-", exc
    print(response, file=sink, flush=True)
    return failure


def receive(pipes: tuple[TextIO, TextIO], start: float, limit: int, callback: Consumer | None,
            propose: Proposal | None) -> Sample:
    sink, source = pipes
    ids: list[int] = []
    first, initial = None, 0
    failure = None
    for line in source:
        if line.startswith("T "):
            first = first or perf_counter()
            chunk = tuple(map(int, line[2:].split(",")))
            initial = initial or len(chunk)
            ids.extend(chunk)
            failure = notify(callback, chunk, failure)
            continue
        if line.startswith("D "):
            failure = send_draft(sink, line, ids, propose, failure)
            continue
        if not line.startswith("DONE "):
            raise RuntimeError("Unexpected engine response")
        if failure:
            raise failure
        return done(line, ids, first, start, limit, initial)
    raise RuntimeError("Engine exited during generation")


def sampling_seed(seed: int | None) -> int:
    if seed is None:
        return randbits(64)
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("Expected an unsigned 64-bit seed")
    return seed


def request_header(mode: str, limit: int, propose: Proposal | None, temperature: float,
                   seed: int | None = None) -> str:
    if not temperature and seed is not None:
        raise ValueError("A seed requires sampling")
    if not 0 <= temperature <= 2:
        raise ValueError("Temperature outside [0, 2]")
    if propose is not None:
        if mode != "hybrid" or temperature:
            raise ValueError("External proposals require greedy hybrid decoding")
        return f"GEN_O {mode} {limit}"
    if temperature:
        return f"GEN_S {mode} {limit} {temperature} 1 0 {sampling_seed(seed)}"
    return f"GEN {mode} {limit}"


def generate(pipes: tuple[TextIO, TextIO], mode: str, prompt: list[int], limit: int,
             window: int = 4096, callback: Consumer | None = None, propose: Proposal | None = None,
             *, temperature: float = 0, seed: int | None = None) -> Sample:
    if not all((mode in (*MODES, "base"), prompt, limit > 0, len(prompt) + limit <= window-16)):
        raise ValueError(f"Invalid mode or prompt + output exceeds {window-16} tokens")
    header = request_header(mode, limit, propose, temperature, seed)
    request = f"{header} 248044,248046 " + ",".join(map(str, prompt))
    start = perf_counter()
    print(request, file=pipes[0], flush=True)
    return receive(pipes, start, limit, callback, propose)
