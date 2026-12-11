"""Speculate from an existing file. Never trust predictions beyond the first rejection."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import TextIO

from .engine import STOPS, generate


@dataclass(frozen=True, slots=True)
class Edit:
    ids: tuple[int, ...]
    passes: int
    fallback: int
    wall_ms: float


def check(pipes: tuple[TextIO, TextIO], context: list[int], draft: list[int]) -> list[int]:
    sink, source = pipes
    tokens = context + draft[:-1]
    if not context or not draft or len(tokens) > 4080:
        raise ValueError("Span does not fit")
    print("GEN span", len(draft), "-", ",".join(map(str, tokens)), file=sink, flush=True)
    fields = source.readline().split()
    if fields[:1] != ["SPAN"] or len(fields) != len(draft) + 1:
        raise RuntimeError("Span verification requires the patched NVFP4 engine")
    return list(map(int, fields[1:]))


def accepted(draft: list[int], guesses: list[int]) -> list[int]:
    for index, (proposal, actual) in enumerate(zip(draft, guesses, strict=True)):
        if proposal != actual or actual in STOPS:
            return guesses[:index + 1]
    return guesses


def realign(source: list[int], result: list[int], cursor: int) -> int:
    """Find the closest source position after eight unchanged tokens."""
    candidates = range(max(cursor - 48, 8), min(cursor + 48, len(source)) + 1)
    matches = (i for i in candidates if source[i-8:i] == result[-8:])
    return min(matches, key=lambda i: abs(cursor - i), default=len(source))


def finished(result: list[int], limit: int) -> bool:
    return len(result) >= limit or bool(result and result[-1] in STOPS)


def insertion(block: list[int], passes: int) -> bool:
    return len(block) == 1 and passes == 2


def edit(pipes: tuple[TextIO, TextIO], prompt: list[int], source: list[int], limit: int) -> Edit:
    if not all((limit > 0, prompt, len(prompt) + limit <= 4080)):
        raise ValueError("Invalid edit size")
    start = perf_counter()
    result: list[int] = []
    cursor = passes = fallback = 0
    while all((cursor < len(source), passes < 5, not finished(result, limit))):
        proposal = source[cursor:cursor + limit - len(result)]
        block = accepted(proposal, check(pipes, prompt + result, proposal))
        result.extend(block)
        cursor += len(block)
        passes += 1
        if insertion(block, passes):
            cursor -= 1  # Try a one-token insertion before paying for re-alignment.
        elif len(block) < 16 and not finished(result, limit):
            tail = generate(pipes, "hybrid", prompt + result, min(32, limit - len(result)))
            result.extend(tail.ids)
            fallback += len(tail.ids)
            cursor = realign(source, result, cursor)
    if not finished(result, limit):
        tail = generate(pipes, "hybrid", prompt + result, limit - len(result))
        result.extend(tail.ids)
        fallback += len(tail.ids)
    return Edit(tuple(result), passes, fallback, (perf_counter() - start) * 1000)
