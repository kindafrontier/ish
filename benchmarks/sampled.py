"""Time the public conversation and prose inputs with temperature 0.6."""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from audit import need
from cases import checked
from ish.engine import generate, resident
from ish.rolling import Configuration, Sampling, digest, timings

FIXTURES = {
    "conv": "d11820f93433545689cb29d964b924bb8dccae38ce3513ae07c8e33352705ca0",
    "prose": "0677b11b48ba92d4aedcfa19fb1b4cb33c20fb560b8e72f0fcd4a7e8a410521f",
}


def sample(engine: Path, models: Path, folder: Path, blocks: bool = False) -> None:
    jobs = {name: list(map(int, checked(folder / f"{name}.ids", h).strip().split(",")))
            for name, h in FIXTURES.items()}
    cfg = (Configuration(engine, models, 65536, 12, roll=2048, sampling=Sampling(0)) if blocks
           else Configuration(engine, models, 65536, 12, reasoning=True))
    with resident(cfg.command()) as pipes:
        generate(pipes, "hybrid", jobs["conv"], 96, cfg.window, temperature=0.6, seed=1)
        for rep in range(5):
            for name in tuple(jobs)[::1 if rep%2 == 0 else -1]:
                ids = jobs[name]
                reply = generate(pipes, "hybrid", ids, 1200, cfg.window, temperature=0.6, seed=42+rep)
                print(json.dumps({"case": name, "seed": 42+rep, "temperature": 0.6, "limit": 1200,
                                  "input": len(ids), "prompt_hash": digest(tuple(ids)),
                                  "id_hash": digest(reply.ids), **timings(reply)}), flush=True)


@dataclass(frozen=True, slots=True)
class Reading:
    case: str
    seed: int
    temperature: float
    limit: int
    input: int
    prompt_hash: str
    id_hash: str
    tokens: int
    initial: int
    stopped: bool
    first_ms: float
    elapsed_ms: float
    decode_tps: float
    wall_tps: float

    def check(self) -> None:
        need(self.temperature == 0.6 and self.limit == 1200, "Unexpected sampling settings")
        need(0 < self.tokens <= self.limit-int(self.stopped), "Invalid sample length")
        need(self.stopped or self.tokens == self.limit, "Premature sample end")
        need(1 <= self.initial <= self.tokens+int(self.stopped), "Invalid first chunk")
        need(0 < self.first_ms < self.elapsed_ms < math.inf, "Invalid sample time")
        decode = 1000*max(0, self.tokens-self.initial)/(self.elapsed_ms-self.first_ms)
        need(math.isclose(self.decode_tps, decode), "Wrong sampled decode speed")
        need(math.isclose(self.wall_tps, 1000*self.tokens/self.elapsed_ms), "Wrong sampled request speed")
        for checksum in (self.prompt_hash, self.id_hash):
            need(len(checksum) == 64 and set(checksum) <= set("0123456789abcdef"), "Bad sample hash")


def readings(path: Path, asset: Path | None) -> list[Reading]:
    with path.open() as source:
        rows = [Reading(**json.loads(line)) for line in source]
    expected = [(k, 42+i) for i in range(5) for k in tuple(FIXTURES)[::1 if i%2 == 0 else -1]]
    need([(r.case,r.seed) for r in rows] == expected, "Wrong sample order or seeds")
    for row in rows:
        row.check()
    for key, checksum in FIXTURES.items():
        prompts = {(r.input, r.prompt_hash) for r in rows if r.case == key}
        need(len(prompts) == 1 and next(iter(prompts))[0] > 0, "Inconsistent input")
        if asset is not None:
            ids = tuple(map(int, checked(asset / f"{key}.ids", checksum).strip().split(",")))
            need(prompts == {(len(ids), digest(ids))}, "Sampled prompt differs from fixture")
    return rows


def compare(stock: Path, patched: Path, asset: Path | None = None) -> None:
    pairs = list(zip(readings(stock, asset), readings(patched, asset), strict=True))
    for x,y in pairs:
        need((x.input, x.prompt_hash) == (y.input, y.prompt_hash), "Sampled prompts differ")
        need((x.id_hash, x.tokens, x.stopped) == (y.id_hash, y.tokens, y.stopped), "Sampled outputs differ")
    for name in FIXTURES:
        runs = [(x,y) for x,y in pairs if x.case == name]
        for i, label in enumerate(("upstream", "patched")):
            decode = median(pair[i].decode_tps for pair in runs)
            request = median(pair[i].wall_tps for pair in runs)
            print(f"{name:6} {label:8} {decode:8.1f} decode/s {request:8.1f} wall/s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", type=Path, nargs=2, metavar=("STOCK", "PATCHED"))
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--blocks", action="store_true", help="Enable the optional long-draft sampler")
    parser.add_argument("--models", type=Path)
    parser.add_argument("--asset", type=Path, help="Folder containing conv.ids and prose.ids")
    cli = parser.parse_args()
    if cli.compare:
        compare(*cli.compare, asset=cli.asset)
    elif cli.engine and cli.models and cli.asset:
        sample(cli.engine, cli.models, cli.asset, cli.blocks)
    else:
        parser.error("Need --compare or --engine, --models and --asset")


if __name__ == "__main__":
    main()
