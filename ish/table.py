"""Learn a literal row template from two completed examples. The model scores every suggestion."""
from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import TYPE_CHECKING

from .engine import Proposal

if TYPE_CHECKING:
    from tokenizers import Tokenizer

Rows = tuple[tuple[str, ...], ...]


def read_table(path: Path) -> tuple[str, Rows]:
    text = path.read_text(encoding="utf-8-sig").rstrip("\n")
    with io.StringIO(text) as data:
        header, *rows = csv.reader(data, strict=True)
    if not header or len(rows) < 3 or any(len(r) != len(header) for r in rows):
        raise ValueError("Expected a CSV header and at least three rows with matching columns")
    if "<|" in text or any(x in text for x in ("<think>", "</think>")):
        raise ValueError("Control token in CSV")
    return text, tuple(map(tuple, rows))


def render(example: str, rows: Rows) -> str:
    # Match longer values first. Neither the data nor the answer is a format string.
    columns = {value: i for i, value in enumerate(rows[0]) if value}
    if not columns or len(columns) > 128:
        return ""
    fields = "|".join(map(re.escape, sorted(columns, key=len, reverse=True)))
    pieces = re.split("("+fields+")", example)
    if len(pieces) < 3:
        return ""
    return "".join(row[columns[part]] if i%2 else part for row in rows for i, part in enumerate(pieces))


def infer(text: str, rows: Rows) -> str:
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines.pop()
    for start in range(min(5, len(lines))):
        for width in range(1, min(8, (len(lines)-start)//2)+1):
            example = "".join(lines[start:start+width])
            pair = "".join(lines[start:start+2*width])
            if render(example, rows[:2]) != pair:
                continue
            candidate = "".join(lines[:start]) + render(example, rows)
            if candidate.startswith(text):
                return candidate
    return ""


def proposer(tok: Tokenizer, rows: Rows) -> Proposal:
    prediction: tuple[int, ...] = ()

    def offer(committed: tuple[int, ...], cap: int) -> tuple[int, ...] | None:
        nonlocal prediction
        offset = len(committed)
        if not prediction and offset <= 512:
            proposal = infer(tok.decode(list(committed), skip_special_tokens=False), rows)
            if not proposal:
                return ()
            prediction = tuple(tok.encode(proposal, add_special_tokens=False).ids)
        if prediction[:offset] != committed or len(prediction)-offset < 31:
            return None
        return prediction[offset:offset+cap]
    return offer
