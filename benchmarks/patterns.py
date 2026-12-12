"""Other formats and independent checks, kept outside the decoder."""
from __future__ import annotations

import ast
import csv
import io
import json
import re

MESSAGES = {
    "css": "Return CSS only, no fences. Define 96 padding utility classes, one per line, named .pad-1 "
           "through .pad-96 in order. Each has one property, padding, equal to its class number "
           "multiplied by 4 in pixels. Write the literal pixel value in each rule.",
    "inventory": "Create an inventory of 80 individually numbered storage lockers as JSON Lines. No prose "
                 "or fences. Each line is an object with keys locker, aisle, key_code, in_service, in "
                 "that order. Locker is an integer from 301 to 380 inclusive. Aisle cycles through "
                 "north, south, west starting with north. key_code is the string K followed by the "
                 "locker number. Set in_service to true except every fifth locker, starting with 305.",
    "csv": "Make a CSV file for a training plan. Header is week,session,run_meters,rest_seconds. "
           "One row per week in order for weeks 1 through 96. The session alternates steady, tempo, "
           "starting with steady. Week 1 has 800 meters and 60 seconds. Add 25 meters per week. "
           "Rest stays fixed at 60 seconds. Reply with only the raw CSV text.",
    "sqlrows": "Write 80 SQL statements to initialize a partition registry in PostgreSQL. Each statement "
               "inserts one row into shards(shard_id, topic, start_offset, end_offset). Shard IDs run "
               "from 0 to 79 in order. Topic is the string news for every shard. Each shard covers "
               "a contiguous non-overlapping range of 1000 offsets with inclusive endpoints. The first "
               "starts at 0. Use simple literal values only. Return just the SQL, no fences.",
    "call": "Generate a Python module containing 64 distinct top-level functions called channel_1 "
            "through channel_64 in that order. Each function has one parameter called value and one "
            "return statement that adds its channel number to value. No loops, explanations, "
            "type hints, docstrings or fences.",
    "route": "Create an ordered mapping for versioned HTTP redirects. Return only a valid JSON object "
             "mapping the strings /v1/post/1 through /v1/post/100 in order to the corresponding new "
             "paths /articles/1 through /articles/100. No markdown.",
}


def unique(fields: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(fields)
    if len(result) != len(fields):
        raise ValueError("Duplicate JSON field")
    return result


def normalized(text: str) -> str:
    return json.dumps(json.loads(text, object_pairs_hook=unique), separators=(",", ":"))


def inventory(text: str) -> bool:
    rows = [normalized(line) for line in text.strip().splitlines()]
    return rows == [json.dumps(item, separators=(",", ":")) for item in (
        dict(locker=i, aisle=("north", "south", "west")[(i-301) % 3],
             key_code=f"K{i}", in_service=bool(i % 5)) for i in range(301, 381)
    )]


def css(text: str) -> bool:
    rows = [re.sub(r"\s*([{}:;])\s*", r"\1", line.strip()) for line in text.strip().splitlines()]
    return rows == [f".pad-{i}{{padding:{4*i}px;}}" for i in range(1, 97)]


def plan(text: str) -> bool:
    with io.StringIO(text.strip()) as sample:
        header, *rows = list(csv.reader(sample))
    expected = [[str(i), "steady" if i % 2 else "tempo", str(775+i*25), "60"] for i in range(1, 97)]
    return header == ["week", "session", "run_meters", "rest_seconds"] and rows == expected


def shards(text: str) -> bool:
    sql = re.sub(r"\s*([(),;])\s*", r"\1", text.strip())
    sql = re.sub(r"(?i)INSERT\s+INTO\s+shards\(", "insert into shards(", sql)
    return sql.replace("VALUES(", "values(") == "".join(
        f"insert into shards(shard_id,topic,start_offset,end_offset)values({i},'news',{i*1000},{i*1000+999});"
        for i in range(80))


def functions(text: str) -> bool:
    expected = "".join(f"def channel_{i}(value):\n    return value+{i}\n" for i in range(1, 65))
    return ast.dump(ast.parse(text)) == ast.dump(ast.parse(expected))


def redirects(text: str) -> bool:
    actual = list(json.loads(text, object_pairs_hook=unique).items())
    return actual == [(f"/v1/post/{i}", f"/articles/{i}") for i in range(1, 101)]


def structure(text: str) -> bool:
    expected = [
        dict(id=i, name=f"item_{i}", category=("alpha", "beta", "gamma", "delta")[(i-1) % 4],
             value=7*i, active=i % 2 == 0, tags=["t1", "t2"]) for i in range(1, 201)
    ]
    return normalized(text) == json.dumps(expected, separators=(",", ":"))


def valid(case: str, text: str) -> bool:
    validators = {"inventory": inventory, "csv": plan, "css": css, "sqlrows": shards,
                  "call": functions, "route": redirects, "struct": structure}
    try:
        return validators[case](text)
    except (SyntaxError, ValueError, TypeError, AttributeError, csv.Error):
        return False
