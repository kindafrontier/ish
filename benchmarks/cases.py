"""Small, deterministic tasks. Keep task construction and scoring outside the decoder."""
from __future__ import annotations

from typing import TYPE_CHECKING
import ast
import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

if TYPE_CHECKING:
    from tokenizers import Tokenizer

import catalog
from check_edits import valid as valid_edit
from edits import prompts
from transforms import CONVERSIONS, valid as converted
from patterns import MESSAGES, valid as valid_pattern
from variations import VARIATIONS

STRUCT = "e18d5aa0114ed9669ad552c7762a657b2e8dca2b2a87cd3715b60af1bd76350f"
RECIPE = "52e2a32eece05adc29608c7fa6d1b8ec218d5b7a76237c93e6634ade6333c8a6"
FENCE = chr(96)*3
ORIGINALS = {**prompts(False), **prompts(True)}


@dataclass(frozen=True, slots=True)
class Case:
    name: str
    ids: tuple[int, ...]
    limit: int


def checked(path: Path | None, digest: str) -> str:
    if path is None:
        raise ValueError("Missing fixture. See benchmarks/ROLL.md for download commands.")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Fixture changed at {path}")
    return raw.decode()


def strip(text: str) -> str:
    return text.strip().removeprefix(FENCE + "python\n").removesuffix(FENCE).strip()


def validate(case: str, text: str) -> bool | None:
    name = case.split("-", 1)[0]
    if name == "catalog":
        return catalog.valid(case, text)
    if case in VARIATIONS:
        return text.strip("\r\n") == VARIATIONS[case].expected
    if case in CONVERSIONS:
        return converted(text, CONVERSIONS[case])
    if name in MESSAGES or name == "struct":
        return valid_pattern(name, text)
    return edit_passed(case, text) if case in ORIGINALS else None


def edit_passed(case: str, text: str) -> bool:
    before = ORIGINALS[case].split("\n\n", 1)[1]
    if not text.strip().startswith(FENCE+"python\n") or not text.strip().endswith(FENCE):
        return False
    try:
        return valid_edit(case, strip(before), strip(text))
    except (SyntaxError, ValueError, TypeError):
        return False


def chat(tok: "Tokenizer", text: str, prefix: str = "") -> tuple[int, ...]:
    msg = ("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
           f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think></think>{prefix}")
    return tuple(tok.encode(msg, add_special_tokens=False).ids)


def recipe(path: Path | None) -> tuple[str, dict[str, str]]:
    # Parse two constants from the pinned public recipe. Never import it.
    tree = ast.parse(checked(path, RECIPE))
    fields = {item.targets[0].id: item.value for item in tree.body
              if isinstance(item, ast.Assign) and isinstance(item.targets[0], ast.Name)}
    return ast.literal_eval(fields["_FILLER_TEMPLATE"]), ast.literal_eval(fields["PROMPTS"])


def padded(tok: "Tokenizer", size: int, key: str, section: str, source: tuple[int, ...] = (),
           task: str = "") -> tuple[int, ...]:
    prefix = f"[Run-Nonce: ish-{size}-{key}-c1-r0-s0]\n"
    ratio = 4.0
    for _ in range(6):
        chunks: list[str] = []
        used = len(prefix)
        while used < round(size * ratio):
            chunks.append(section.format(idx=len(chunks)+1))
            used += len(chunks[-1])
        body = prefix + "".join(chunks) + "\nNow complete the following task:\n"
        if source:
            # Insert background after the user tag. Keep every original task and assistant token.
            ids = source[:3] + tuple(tok.encode(body, add_special_tokens=False).ids) + source[3:]
        else:
            ids = chat(tok, body + (task or MESSAGES[key]))
        if abs(len(ids)-size) <= max(32, 0.02*size):
            return ids
        ratio *= size / len(ids)
    raise ValueError("Could not reach requested context")


def length_cases(name: str, tok: "Tokenizer", asset: Path | None, contexts: tuple[int, ...]) -> list[Case]:
    if name == "catalog":
        return [Case(f"catalog-{d}-{n}", catalog.encode(n, d, lambda value: chat(tok, value)), 6144)
                for n in contexts for d in catalog.DEPTHS]
    if name == "padded" and asset is not None:
        section, _ = recipe(asset / "recipe.txt")
        original = tuple(map(int, checked(asset / "bench/struct.ids", STRUCT).strip().split(",")))
        return [Case(f"struct-{n}", padded(tok, n, "struct", section, original), 8192) for n in contexts]
    section, prompts = recipe(asset)
    if name == "mixed":
        return [Case(f"{k}-{n}", padded(tok, n, k, section, task=t), 256)
                for n in contexts for k, t in prompts.items()]
    if name == "context":
        return [Case(f"{k}-{n}", padded(tok, n, k, section), 6144) for n in contexts
                for k in ("route", "css", "sqlrows")]
    raise ValueError(f"Unknown suite or missing --asset directory for {name}")


def cases(name: str, tok: "Tokenizer", asset: Path | None, contexts: tuple[int, ...]) -> list[Case]:
    if name == "pattern":
        ids = checked(asset, STRUCT).strip().split(",")
        return [Case("struct", tuple(map(int, ids)), 8192)] + [
            Case(k, chat(tok, v), 6144) for k, v in MESSAGES.items()]
    if name == "variations":
        return [Case(k, chat(tok, v.prompt), 4096) for k,v in VARIATIONS.items()]
    if name == "table":
        return [Case(k, chat(tok, t.prompt()), 6144) for k, t in CONVERSIONS.items()]
    if name == "edit":
        return [Case(k, chat(tok, v), 1152) for k, v in ORIGINALS.items()]
    if name == "plain":
        simple = json.loads(Path(__file__).with_name("prompts.json").read_text())
        return [Case(k, chat(tok, v), 384) for k, v in simple.items()]
    return length_cases(name, tok, asset, contexts)
