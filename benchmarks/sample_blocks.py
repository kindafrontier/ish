"""Compare seeded top-64 sampling with and without long drafts on the same public inputs."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING

from audit import Row, durations, need, policy, proof, compare
from cases import Case, cases, chat, validate
from ish.engine import generate, resident
from ish.rolling import Configuration, Pipes, Sampling, counters, digest, divergence, timings

if TYPE_CHECKING:
    from tokenizers import Tokenizer


@dataclass(frozen=True, slots=True)
class Pair:
    seed: int
    temperature: float
    base: Row
    wide: Row


def trial(job: Case, pipes: Pipes, cfg: Configuration, tok: Tokenizer, rep: int, seed: int) -> Pair:
    answers = {}
    for name in ("base", "hybrid")[::1 if rep%2 == 0 else -1]:
        result = generate(pipes, name, list(job.ids), job.limit, cfg.window, temperature=0.6, seed=seed)
        answers[name] = (result, counters(pipes, cfg))
    base = answers["base"][0]

    def row(name: str) -> Row:
        sample, stats = answers[name]
        text = tok.decode(list(sample.ids), skip_special_tokens=True)
        return Row("pattern", job.name, name, rep, cfg.window, cfg.suffix, cfg.roll, cfg.copy, len(job.ids),
                   digest(job.ids), job.limit, digest(sample.ids), divergence(sample.ids, base.ids),
                   validate(job.name, text), ids=list(sample.ids), answer=text, **timings(sample), **asdict(stats))
    return Pair(seed, 0.6, row("base"), row("hybrid"))


def tasks(tok: Tokenizer, asset: Path) -> list[Case]:
    # Sampling can add whitespace. Give both modes enough room to finish.
    first, *rest = cases("pattern", tok, asset, ())
    return [replace(first, limit=16384), *rest]


def run(engine: Path, models: Path, asset: Path) -> None:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(models / "tokenizer-compat/tokenizer.json"))
    cfg = Configuration(engine, models, 65536, 12, roll=2048, sampling=Sampling(0))
    jobs = tasks(tok, asset)
    with resident(cfg.command()) as pipes:
        counters(pipes, cfg)
        prime = chat(tok, "Briefly explain the difference between a river delta and an estuary.")
        generate(pipes, "hybrid", list(prime), 96, cfg.window, temperature=0.6, seed=1)
        for job in jobs:
            for rep in range(5):
                pair = trial(job, pipes, cfg, tok, rep, 42+rep)
                print(json.dumps(asdict(pair), ensure_ascii=False), flush=True)


def read(path: Path) -> list[Pair]:
    with path.open() as handle:
        return [Pair(x["seed"], x["temperature"], Row(**x["base"]), Row(**x["wide"])) for x in map(json.loads, handle)]


def check(pair: Pair, tok: Tokenizer | None) -> None:
    a, b = pair.base, pair.wide
    need((a.policy,b.policy) == ("base","hybrid") and a.case == b.case, "Invalid pair")
    need(a.suite == b.suite == "pattern" and a.rep == b.rep, "Unexpected task")
    need(a.identity() == b.identity() and a.kv == "bf16" and a.window == 65536, "Settings differ")
    need(pair.temperature == 0.6 and pair.seed == a.rep+42 == b.rep+42, "Modified sampling settings")
    for r in (a,b):
        durations(r)
        policy(r)
        compare(r, tuple(a.ids or []), *proof(r,tok))


def report(path: Path, tok: Tokenizer | None, asset: Path) -> None:
    from patterns import MESSAGES
    pairs = read(path)
    order = [(case, i) for case in ("struct", *MESSAGES) for i in range(5)]
    need([(p.base.case,p.base.rep) for p in pairs] == order, "Missing or shuffled trials")
    for pair in pairs:
        check(pair, tok)
    if tok:
        jobs = tasks(tok, asset)
        inputs = {(p.base.case,p.base.input,p.base.prompt_hash,p.base.limit) for p in pairs}
        need(inputs == {(j.name,len(j.ids),digest(j.ids),j.limit) for j in jobs}, "Bad sampled input")
    print("Sampled   base/s   wide/s    same     valid (base, ish)")
    for case in ("struct", *MESSAGES):
        group = [p for p in pairs if p.base.case == case]
        same = sum(p.wide.first_diff is None for p in group)
        score = [sum(bool(r.valid) for r in rows) for rows in ([p.base for p in group],[p.wide for p in group])]
        base = median(p.base.wall_tps for p in group)
        wide = median(p.wide.wall_tps for p in group)
        print(f"{case:9} {base:7.1f}  {wide:7.1f}   {same}/5      {score[0]}/5, {score[1]}/5")
    total = sum(p.wide.first_diff is None for p in pairs)
    valid = sum(p.wide.valid is True for p in pairs)
    print(f"Same sampled tokens {total}/{len(pairs)}, passed checks {valid}/{len(pairs)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=Path("engine/ish_sample"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--asset", type=Path, default=Path("fixtures/bench/struct.ids"))
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    tok = None
    if args.tokenizer:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(args.tokenizer))
    if args.audit:
        report(args.audit, tok, args.asset)
    else:
        run(args.engine, args.models, args.asset)


if __name__ == "__main__":
    main()
