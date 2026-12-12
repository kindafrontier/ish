"""Synthetic uneven CSV rows, independently validated output formats."""
from __future__ import annotations

import csv
from dataclasses import dataclass
import io
import json
import random
import re

from patterns import normalized


@dataclass(frozen=True, slots=True)
class Convert:
    name: str
    header: str
    rows: tuple[tuple[str, ...], ...]
    instruction: str

    def source(self) -> str:
        with io.StringIO() as data:
            writer = csv.writer(data, lineterminator="\n")
            writer.writerow(self.header.split(","))
            writer.writerows(self.rows)
            return data.getvalue().rstrip()

    def prompt(self) -> str:
        return f"{self.instruction} Keep all rows in their original order. No fences or prose.\n\n{self.source()}"


WORDS = ("acorn amber apex arrow aspen basil beach birch blue box bronze canal canyon cedar cherry "
         "chestnut circle clay cloud coast cobalt copper coral cotton cove cream crown dawn desert dune eagle "
         "east elm ember fern ferry field fir forest garden gate glass gold grain green harbor hazel hill "
         "indigo island ivy jade jet juniper lake lark leaf light lilac lime linen lotus maple marble meadow "
         "metal mist moss navy oak ocean olive orchard peach pearl pine plum pond quartz rain reed ridge "
         "river rock rose sand sage sea shadow silver sky snow south spring star stone sun teal tide trail "
         "valley water wave west white willow wind winter wood yellow").split()


def generate(seed: int = 913, count: int = 64) -> list[Convert]:
    rng = random.Random(seed)
    values = rng.sample([x+"-"+y for x in WORDS for y in WORDS if x != y], 5*count)
    numbers = rng.sample(range(115, 9975), 2*count)
    def column(index: int) -> list[str]:
        return values[count*index:count*(index+1)]
    nums = [str(i) for i in numbers]
    joins = tuple(zip(column(0), column(1), nums[:count], strict=True))
    paths = tuple(zip(column(2), column(3), strict=True))
    stats = tuple(zip(column(4), nums[count:], strict=True))
    return [
        Convert("jsonl", "sku,store,stock", joins,
                "Convert the CSV to JSON Lines. One compact object per line. Fields in order are sku (string), store (string), stock (integer)."),
        Convert("insert", "sku,store,stock", joins,
                "Convert this CSV to individual SQL INSERT statements for the table inventory. Include the column list sku, store, stock in each. Use single quotes for text and integers for stock. End each line with a semicolon."),
        Convert("links", "name,page", paths,
                "Convert the CSV to a Markdown bullet list, one line per data row. Use exactly - [name](/docs/page) with the values substituted."),
        Convert("html", "label,id", stats,
                'Convert the CSV to HTML select options. Format each data row as <option value="id">label</option> on one line. Do not include a select tag.'),
    ]


def json_ok(text: str, case: Convert) -> bool:
    expected = [dict(sku=a, store=b, stock=int(n)) for a, b, n in case.rows]
    return all(normalized(line) == json.dumps(obj, separators=(",", ":"))
               for line, obj in zip(text.strip().splitlines(), expected, strict=True))


def inserts(lines: list[str], case: Convert) -> bool:
    statement = re.compile(
        r"(?i:insert\s+into\s+inventory\s*\(\s*sku\s*,\s*store\s*,\s*stock\s*\)\s*values)"
        r"\s*\(\s*'([^']+)'\s*,\s*'([^']+)'\s*,\s*([0-9]+)\s*\)\s*;\s*"
    )
    actual = [m.groups() if (m := statement.fullmatch(line)) else () for line in lines]
    return actual == list(case.rows)


def valid(text: str, case: Convert) -> bool:
    rows = text.strip().splitlines()
    try:
        match case.name:
            case "jsonl":
                return json_ok(text, case)
            case "links":
                return rows == [f"- [{a}](/docs/{b})" for a, b in case.rows]
            case "html":
                return rows == [f'<option value="{b}">{a}</option>' for a, b in case.rows]
            case "insert":
                return inserts(rows, case)
            case _:
                raise KeyError(case.name)
    except ValueError:
        return False


CONVERSIONS = {f"{t.name}-{n}": t for seed, n in ((913, 64), (5783, 103)) for t in generate(seed, n)}
