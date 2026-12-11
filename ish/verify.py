"""Vote on short final answers. Only the caller can supply an arithmetic check."""
from __future__ import annotations

import ast
import json
import operator
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from fractions import Fraction
from http.client import HTTPException

from .finish import Endpoint, options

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
    value = re.sub(r"^ANSWER:\s*", "", last, flags=re.I).strip()
    if match := re.fullmatch(r"\\boxed\{([^{}]*)\}", value):
        value = match[1].strip()
    if re.fullmatch(r"-?\d{1,64}(?:\.\d{1,64}|/[1-9]\d{0,63})?", value):
        return str(Fraction(value))
    return value


@dataclass(frozen=True, slots=True)
class Vote:
    answer: str
    inputs: int
    outputs: int
    error: str = ""


@dataclass(frozen=True, slots=True)
class Verdict:
    answer: str | None
    votes: dict[str, int]
    failures: int
    blanks: int
    inputs: int
    outputs: int


def decide(samples: list[Vote], expected: str | None = None) -> Verdict:
    counts = Counter(v.answer for v in samples if v.answer)
    winner = next((a for a, n in counts.items() if n * 2 > len(samples)), None)
    if expected is not None and winner != expected:
        winner = None
    return Verdict(winner, dict(counts), sum(bool(v.error) for v in samples),
                   sum(not v.error and not v.answer for v in samples),
                   sum(v.inputs for v in samples), sum(v.outputs for v in samples))


def verify(endpoint: Endpoint, prompt: str, count: int, check: str | None = None) -> Verdict:
    if not 2 <= count <= 16:
        raise ValueError("Choose between 2 and 16 independent requests")
    expected = arithmetic(check) if check is not None else None

    def sample(index: int) -> Vote:
        try:
            result = endpoint.ask(prompt, temperature=(0.2, 0.5, 0.8)[index % 3])
            return Vote(normalize(result.text), result.inputs, result.outputs)
        except (OSError, HTTPException, ValueError, KeyError, IndexError, TypeError) as exc:
            return Vote("", 0, 0, type(exc).__name__)

    with ThreadPoolExecutor(max_workers=count) as pool:
        return decide(list(pool.map(sample, range(count))), expected)


def main() -> None:
    parser = options()
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--check", help="Require the majority to match this arithmetic expression")
    parser.add_argument("prompt")
    args = parser.parse_args()
    endpoint = Endpoint(args.base, args.model, args.budget, args.reserve)
    result = verify(endpoint, args.prompt, args.samples, args.check)
    print(json.dumps(asdict(result)))
    if result.answer is None:
        raise SystemExit(2)
