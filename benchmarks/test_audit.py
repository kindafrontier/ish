"""Regression tests for the public evidence reader. No GPU, model or network required."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import unittest

import audit
import catalog
import line_budget
import stream_trace
import counted
import patterns
import sampled
import sample_blocks
from verify_release import Request, check_request

ROOT = Path(__file__).resolve().parent / "rtx5090"


class ReceiptTests(unittest.TestCase):
    def test_constrained(self) -> None:
        with (ROOT / "constrained.jsonl").open() as file:
            first = line_budget.parse(next(file))
        with (ROOT / "catalog.jsonl").open() as file:
            control = next(r for r in (audit.Row(**json.loads(line)) for line in file) if r.policy == "hybrid")
        line_budget.check(first, control, None)
        for bad in (replace(first, delivered=False), replace(first, required=255), replace(first, total_ms=1),
                    replace(first, closed=2), replace(first, row=replace(first.row, answer="wrong"))):
            with self.assertRaises(ValueError):
                line_budget.check(bad, control, None)

    def test_catalog_lookup(self) -> None:
        cases = catalog.jobs(50, 100)
        self.assertEqual(len({r.number for r in cases}), 100)
        self.assertEqual(catalog.jobs(50, 1)[0], cases[0])
        expected = cases[0].files()
        self.assertTrue(catalog.valid("catalog-50-8192", expected+"\n"))
        self.assertFalse(catalog.valid("catalog-50-8192", cases[1].files()))
        self.assertFalse(catalog.valid("catalog-50-8192", "\n".join(expected.splitlines()[1:])))
        self.assertFalse(catalog.valid("catalog-50-8192", expected.replace(".webp", ".jpg")))

    def test_trace_consistency(self) -> None:
        rows = audit.read(ROOT / "pattern.jsonl", 5, [], None)
        ref = next(r for r in rows if r.case == "struct" and r.policy == "hybrid")
        with (ROOT / "trace.jsonl").open() as f:
            _, row = [stream_trace.Trace(**json.loads(line)) for line in f]
        stream_trace.verify(row, ref)
        with self.assertRaisesRegex(ValueError, "times"):
            stream_trace.verify(replace(row, times_ms=list(reversed(row.times_ms))), ref)
        with self.assertRaisesRegex(ValueError, "blocks"):
            stream_trace.verify(replace(row, accepted=0), ref)

    def test_one_class_per_line(self) -> None:
        css = "\n".join(f".pad-{i} {{ padding: {4*i}px; }}" for i in range(1, 97))
        self.assertTrue(patterns.css(css))
        self.assertFalse(patterns.css(css.replace(" { ", " {\n  ")))
        self.assertFalse(patterns.css(css.replace("\n", " ")))
        self.assertFalse(patterns.css(css.replace("384px", "385px")))

    def test_reference_tokens(self) -> None:
        rows = audit.read(ROOT / "pattern.jsonl", 5, [], None)
        source = [r for r in rows if r.case == "struct"]
        self.assertEqual(len(source), 11)
        ref, *rest = source
        self.assertEqual((ref.input, ref.tokens, ref.valid), (98, 7229, True))
        with self.assertRaisesRegex(ValueError, "digest"):
            audit.check([replace(ref, ids=[5]), *rest], 5, None)
        with self.assertRaisesRegex(ValueError, "Invalid task score"):
            audit.check([replace(ref, answer="[]"), *rest], 5, None)
        with self.assertRaisesRegex(ValueError, "reordered"):
            audit.check(source[:-1], 5, None)

    def test_rates_and_policy(self) -> None:
        ref = audit.read(ROOT / "plain.jsonl", 5, [], None)[0]
        with self.assertRaisesRegex(ValueError, "Wall speed"):
            audit.durations(replace(ref, wall_tps=2*ref.wall_tps))
        with self.assertRaisesRegex(ValueError, "clock"):
            audit.durations(replace(ref, elapsed_ms=float("nan")))
        with self.assertRaisesRegex(ValueError, "wide proposals"):
            audit.policy(replace(ref, blocks=1, drafted=1))

    def test_counted_fallback(self) -> None:
        rows = audit.read(ROOT / "variations.jsonl", 3, [], None)
        with (ROOT / "counted.jsonl").open() as f:
            entries = [counted.Attempt(**json.loads(line)) for line in f]
        retry = next(r for r in entries if r.mode == "base")
        counted.inspect(retry, rows)
        with self.assertRaisesRegex(ValueError, "Wrong retry"):
            counted.inspect(replace(retry, mode="hybrid", retry_ms=0), rows)
        with self.assertRaisesRegex(ValueError, "Incorrect line count"):
            counted.inspect(replace(retry, delivered=False), rows)
        with self.assertRaisesRegex(ValueError, "Missing retry time"):
            counted.inspect(replace(retry, total_ms=retry.fast_ms), rows)

    def test_sampled(self) -> None:
        row = sampled.readings(ROOT / "sampled-stock.jsonl", None)[0]
        with self.assertRaisesRegex(ValueError, "sampling settings"):
            replace(row, temperature=0.0).check()
        with self.assertRaisesRegex(ValueError, "request speed"):
            replace(row, wall_tps=row.decode_tps).check()

    def test_seeded_pairs(self) -> None:
        pairs = sample_blocks.read(ROOT / "sample-blocks.jsonl")
        row = pairs[0]
        with self.assertRaisesRegex(ValueError, "sampling settings"):
            sample_blocks.check(replace(row, seed=1), None)
        bad = replace(row.wide, first_diff=3)
        with self.assertRaisesRegex(ValueError, "False parity"):
            sample_blocks.check(replace(row, wide=bad), None)
        failed = {(p.base.case, p.seed) for p in pairs if not p.wide.valid}
        self.assertEqual(failed, {("inventory", s) for s in range(42, 47)} | {("css", 42), ("css", 46)})
        self.assertEqual(sum(p.base.id_hash == p.wide.id_hash for p in pairs), 35)

    def test_stream(self) -> None:
        with (ROOT / "chat.jsonl").open() as f:
            sample = next(r for r in (Request(**json.loads(x)) for x in f) if r.stream)
        check_request(sample, sample.sha256, 7229)
        with self.assertRaisesRegex(ValueError, "Bad stream"):
            check_request(replace(sample, first_ms=None), sample.sha256, 7229)
        with self.assertRaisesRegex(ValueError, "differs"):
            check_request(sample, "wrong", 7229)


if __name__ == "__main__":
    unittest.main()
