"""Generate, edit or compare decoding modes on your own prompts."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from .chat import encode_chat
from .expect import Expectation, Items, Lines
from .lines import complete_file
from .engine import MODES, Sample, generate, resident, sampling_seed
from .rolling import Configuration, Pipes, Sampling, complete, counters, digest, divergence, timings
from .table import proposer, read_table


@dataclass(frozen=True, slots=True)
class Trial:
    task: str
    mode: str
    repeat: int
    input_tokens: int
    output_tokens: int
    decode_tps: float
    wall_tps: float
    accepted: float
    first_ms: float
    elapsed_ms: float
    digest: str
    first_diff: int | None


def record(name: str, mode: str, index: int, size: int, sample: Sample, ref: tuple[int, ...]) -> Trial:
    measured = timings(sample)
    return Trial(name, mode, index, size, int(measured["tokens"]), float(measured["decode_tps"]),
                 float(measured["wall_tps"]), sample.accepted, sample.first_ms, sample.elapsed_ms,
                 digest(sample.ids), divergence(sample.ids, ref))


def recommend(rows: list[Trial]) -> str | None:
    # An unstable baseline also invalidates the comparison.
    if any(r.first_diff is not None and r.mode == "nospec" for r in rows):
        return None
    qualified = {}
    for mode in (*MODES, "roll"):
        subset = [r for r in rows if r.mode == mode]
        if subset and all(r.first_diff is None for r in subset):
            qualified[mode] = statistics.median(r.elapsed_ms for r in subset)
    return min(qualified, key=qualified.__getitem__) if qualified else None


def race(pipes: Pipes, cfg: Configuration, name: str, ids: list[int], limit: int, repeats: int) -> list[Trial]:
    rows = []
    reference = ()
    modes = (*MODES, "roll") if cfg.roll else MODES
    wire = {"hybrid": "base", "roll": "hybrid"} if cfg.roll else {}
    for index in range(repeats):
        turn = index % len(modes)
        for mode in modes[turn:] + modes[:turn]:
            sample = generate(pipes, wire.get(mode, mode), ids, limit, cfg.window)
            reference = reference or sample.ids
            rows.append(record(name, mode, index, len(ids), sample, reference))
    return rows


def encode(models: Path, prompt: str) -> list[int]:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(models / "tokenizer-compat/tokenizer.json"))
    return list(encode_chat(tok, [{"role": "user", "content": prompt}]))


def message(args: argparse.Namespace) -> str:
    if args.edit:
        code = args.edit.read_text().rstrip("\n")
        fence = chr(96) * 3
        prompt = (f"{args.instruction} Return the entire updated file in a Python code block.\n\n"
                  f"{fence}python\n{code}\n{fence}")
    else:
        prompt = sys.stdin.read() if args.prompt == "-" else args.prompt
    return prompt


def configuration(args: argparse.Namespace) -> Configuration:
    n = args.suffix or (7 if args.edit else 12)
    block = args.block if args.block is not None else (512 if args.edit else 2048)
    return Configuration(args.engine, args.models, args.window, n,
                         roll=0 if args.edit else block, copy=block if args.edit else 0, kv=args.kv, sampling=args.sampling)


def run(args: argparse.Namespace) -> None:
    from tokenizers import Tokenizer

    cfg = configuration(args)
    tok = Tokenizer.from_file(str(cfg.models / "tokenizer-compat/tokenizer.json"))
    offer = None
    if args.table:
        source, rows = read_table(args.table)
        prompt = f"{args.instruction} Keep all rows in their original order. No fences or prose.\n\n{source}"
        offer = proposer(tok, rows)
    else:
        prompt = message(args)
    ids = encode_chat(tok, [{"role": "user", "content": prompt}])
    if args.constrain_lines is not None:
        return complete_file(cfg, list(ids), args.limit, tok, args.constrain_lines)
    complete(cfg, list(ids), args.limit, tok, args.check, offer, args.rule)


def suite(args: argparse.Namespace) -> None:
    suffix = args.suffix or 12
    prompts = json.loads(args.suite.read_text())
    if not all((isinstance(prompts, dict), prompts, args.repeat > 0)):
        raise SystemExit("Supply a nonempty JSON object of named prompts and a positive repeat count")
    from tokenizers import Tokenizer

    cfg = Configuration(args.engine, args.models, args.window, suffix, roll=args.block or 0, kv=args.kv)
    tok = Tokenizer.from_file(str(cfg.models / "tokenizer-compat/tokenizer.json"))
    with resident(cfg.command()) as pipes:
        if cfg.roll:
            counters(pipes, cfg)
        for name, prompt in prompts.items():
            ids = list(encode_chat(tok, [{"role": "user", "content": prompt}]))
            rows = race(pipes, cfg, name, ids, args.limit, args.repeat)
            print(json.dumps({"name": name, "suffix": suffix, "selected": recommend(rows),
                              "window": cfg.window, "block": cfg.roll, "kv": cfg.kv,
                              "trials": [asdict(row) for row in rows]}), flush=True)


def options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--serve", type=int, metavar="PORT", help="Resident loopback chat server, greedy and single stream")
    inputs.add_argument("--suite", type=Path)
    inputs.add_argument("--table", type=Path, help="Learn the output format for CSV rows from two generated examples")
    inputs.add_argument("--edit", type=Path, help="Edit a Python file with long prompt drafts")
    inputs.add_argument("--prompt", help="Generate with pattern drafts. Use - to read from stdin.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Use sampled generation with --prompt")
    parser.add_argument("--seed", type=int, help="Reproduce a sampled prompt with the same unsigned 64-bit seed")
    parser.add_argument("--allow-sampling", action="store_true", help="Enable sampled chat with the optional engine")
    parser.add_argument("--reasoning", action="store_true", help="Serve high-effort Qwen4 for finish, verify and bench")
    parser.add_argument("--kv", choices=["bf16", "fp8"], default="bf16", help="FP8 enables experimental sparse attention")
    parser.add_argument("--window", type=int, help="Context window, including 16 reserved positions")
    parser.add_argument("--block", type=int, help="Maximum draft size, default 2048 for prompts or 512 for edits")
    parser.add_argument("--instruction")
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--constrain-lines", type=int, help="Change stopping for standalone LF rows with ish_lines")
    checks.add_argument("--expect-lines", type=int, help="Require this many nonblank lines, including any header")
    checks.add_argument("--expect-items", type=int, help="Require a JSON array of this length")
    parser.add_argument("--check", action="store_true", help="Recompute with greedy fallback")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--suffix", type=int, choices=range(4, 17))
    return validate_options(parser, parser.parse_args())


def validate_lines(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.constrain_lines is not None:
        limit = 8192 if args.limit is None else args.limit
        if not all((args.prompt, not args.check, not args.sampling, 3 <= args.constrain_lines <= limit)):
            parser.error("--constrain-lines needs a greedy prompt, 3 to --limit lines and no --check")


def expectation(parser: argparse.ArgumentParser, args: argparse.Namespace) -> Expectation | None:
    validate_lines(parser, args)
    for count, cls in ((args.expect_lines, Lines), (args.expect_items, Items)):
        if count is None:
            continue
        if count < 1 or args.serve is not None or args.suite:
            parser.error("Use a positive expected count with a one-shot request")
        return cls(count)
    return None


def sampling(parser: argparse.ArgumentParser, args: argparse.Namespace) -> Sampling | None:
    if args.allow_sampling:
        if any((args.serve is None, args.reasoning, args.temperature, args.seed is not None)):
            parser.error("--allow-sampling is for chat servers. Set temperature in the request.")
        return Sampling(0)
    if not args.temperature:
        if args.seed is not None:
            parser.error("--seed requires a positive --temperature")
        return None
    if not all((args.prompt, not args.check, 0 < args.temperature <= 2)):
        parser.error("Use --temperature in (0, 2] with --prompt and without --check")
    try:
        return Sampling(args.temperature, sampling_seed(args.seed))
    except ValueError as error:
        parser.error(str(error))


def validate_options(parser: argparse.ArgumentParser, args: argparse.Namespace) -> argparse.Namespace:
    args.sampling = sampling(parser, args)
    args.rule = expectation(parser, args)
    if args.reasoning and any((args.serve is None, args.block is not None)):
        parser.error("--reasoning requires --serve and cannot use --block")
    if bool(args.edit or args.table) != bool(args.instruction):
        parser.error("Supply --instruction with --edit or --table only")
    if all((args.suite, args.check)):
        parser.error("--suite already checks every candidate against greedy")
    if args.block is not None and not 32 <= args.block <= 4096:
        parser.error("--block must be in 32..4096")
    return args


def chat_server(args: argparse.Namespace) -> None:
    from .local import serve
    if args.check or args.limit is not None:
        raise SystemExit("Use max_tokens in each request. --check is only available for one-shot requests.")
    roll = 0 if args.reasoning else (args.block or 2048)
    cfg = Configuration(args.engine, args.models, 65536 if args.window is None else args.window,
                        args.suffix or 12, roll=roll, reasoning=args.reasoning, kv=args.kv, sampling=args.sampling)
    serve(cfg, args.serve)


def main() -> None:
    args = options()
    if args.serve is not None:
        chat_server(args)
        return
    if args.limit is None:
        args.limit = 384 if args.suite else 8192
    if args.window is None:
        args.window = 4096 if args.suite else 65536
    if args.suite:
        suite(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
