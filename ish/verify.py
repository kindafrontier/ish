"""Vote on short final answers. Only the caller can supply an arithmetic check."""
from __future__ import annotations

import ast
import json
import operator
import re
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from fractions import Fraction
from http.client import HTTPException

from .finish import Endpoint, endpoint_for, options

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def calculate(node: ast.AST) -> Fraction:
    match node:
        case ast.Constant(value=n) if type(n) is int:
            return Fraction(n)
        case ast.UnaryOp(op=ast.USub(), operand=value):
            return -calculate(value)
        case ast.BinOp(left=left, op=op, right=right) if type(op) in OPS:
            return OPS[type(op)](calculate(left), calculate(right))
        case _:
            raise ValueError("Expected integers, parentheses and + - * /")


def arithmetic(expression: str) -> str:
    if not re.fullmatch(r"[-+*/0-9 ()]{1,160}", expression):
        raise ValueError("Expected a short arithmetic expression")
    return str(calculate(ast.parse(expression.strip(), mode="eval").body))


def normalize(text: str) -> str:
    last = text.strip().splitlines()[-1] if text.strip() else ""
    value = re.sub(r"^(?:ANSWER:|####)\s*", "", last, flags=re.I).strip()
    if match := re.fullmatch(r"\\boxed\{(.*)\}", value):
        value = match[1].strip()
    if match := re.fullmatch(r"\\(?:d?frac)\{(-?\d{1,64})\}\{([1-9]\d{0,63})\}", value):
        return str(Fraction(int(match[1]), int(match[2])))
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3}){1,20}(?:\.\d{1,64})?", value):
        value = value.replace(",", "")
    if re.fullmatch(r"[+-]?\d{1,64}(?:\.\d{1,64}|/[1-9]\d{0,63})?", value):
        return str(Fraction(value))
    return value


@dataclass(frozen=True, slots=True)
class Vote:
    answer: str
    inputs: int
    outputs: int
    error: str = ""
    truncated: bool = False


@dataclass(frozen=True, slots=True)
class Verdict:
    answer: str | None
    votes: dict[str, int]
    failures: int
    blanks: int
    truncated: int
    requested: int
    attempted: int
    inputs: int
    outputs: int


def tally(samples: list[Vote]) -> Counter[str]:
    return Counter(v.answer for v in samples if v.answer and not v.error and not v.truncated)


def decide(samples: list[Vote], expected: str | None = None, requested: int | None = None) -> Verdict:
    total = len(samples) if requested is None else requested
    if total < len(samples):
        raise ValueError("More answers than requested")
    counts = tally(samples)
    winner = next((a for a, n in counts.items() if n * 2 > total), None)
    if expected is not None and winner != expected:
        winner = None
    blanks = sum(not any((v.error, v.answer, v.truncated)) for v in samples)
    return Verdict(winner, dict(counts), sum(bool(v.error) for v in samples), blanks,
                   sum(v.truncated for v in samples), total, len(samples),
                   sum(v.inputs for v in samples), sum(v.outputs for v in samples))


def collect(sample: Callable[[int], Vote], count: int, workers: int, expected: str | None) -> list[Vote]:
    if not 1 <= workers <= count:
        raise ValueError("Choose --workers between one and the requested sample count")
    result: list[Vote] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, count, workers):
            result.extend(pool.map(sample, range(start, min(count, start+workers))))
            votes = tally(result)
            best = votes[expected] if expected is not None else max(votes.values(), default=0)
            if best > count//2 or best + count - len(result) <= count//2:
                break
    return result


def verify(endpoint: Endpoint, prompt: str, count: int, check: str | None = None,
           workers: int | None = None) -> Verdict:
    if not 2 <= count <= 16:
        raise ValueError("Choose between 2 and 16 independent requests")
    expected = arithmetic(check) if check is not None else None

    def sample(index: int) -> Vote:
        try:
            result = endpoint.ask(prompt, temperature=(0.2, 0.5, 0.8)[index % 3])
            return Vote(normalize(result.text), result.inputs, result.outputs, truncated=result.truncated)
        except (OSError, HTTPException, ValueError, KeyError, IndexError, TypeError) as exc:
            return Vote("", 0, 0, type(exc).__name__)

    width = count if workers is None else workers
    return decide(collect(sample, count, width, expected), expected, count)


def main() -> None:
    parser = options()
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--workers", type=int, help="Request samples in smaller rounds and stop once decided")
    parser.add_argument("--check", help="Require the majority to match this arithmetic expression")
    parser.add_argument("prompt")
    args = parser.parse_args()
    endpoint = endpoint_for(args)
    result = verify(endpoint, args.prompt, args.samples, args.check, args.workers)
    print(json.dumps(asdict(result)))
    if result.answer is None:
        raise SystemExit(2)
