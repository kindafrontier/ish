"""Small output checks supplied by the caller. Neither one verifies the contents of a field."""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Literal, assert_never


@dataclass(frozen=True, slots=True)
class Lines:
    count: int
    kind: Literal["lines"] = "lines"


@dataclass(frozen=True, slots=True)
class Items:
    count: int
    kind: Literal["items"] = "items"


Expectation = Lines | Items


def invalid_constant(name: str) -> None:
    raise ValueError(f"Invalid JSON constant {name}")


def matches(rule: Expectation, text: str) -> bool:
    match rule:
        case Lines(count):
            rows = text.splitlines()
            return len(rows) == count and all(row.strip() for row in rows)
        case Items(count):
            try:
                array = json.loads(text, parse_constant=invalid_constant)
            except (ValueError, RecursionError):
                return False
            return isinstance(array, list) and len(array) == count
        case _:
            assert_never(rule)
