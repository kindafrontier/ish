from __future__ import annotations

import io
import sys
import unittest
from dataclasses import replace
from pathlib import Path

from ish.engine import STOPS, Sample
from ish.rolling import Configuration, Counters, counters, digest, timings, validate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"benchmarks"))
from audit import Row, check, durations
from cases import validate as judge
from patterns import functions, redirects, structure
from variations import VARIATIONS, variations

CFG = Configuration(Path("engine"), Path("models"), 65536, 12, roll=2048)


def fixture() -> Row:
    ids = [1, 2, 3, STOPS[0]]
    return Row("plain", "water", "nospec", -1, 65536, 12, 2048, 0, 59,
               digest((4, 5)), 384, digest(tuple(ids)), None, None, 3, True,
               2, 4, 1000, 750, 0, 0, 0, 0, 0, ids, "sample")


class TestRolling(unittest.TestCase):
    def test_mode_separation(self) -> None:
        fresh = CFG.command()
        self.assertIn("--ish-roll", fresh)
        self.assertNotIn("--ish-copy", fresh)
        cfg = replace(CFG, roll=0, copy=512, suffix=7)
        self.assertEqual(cfg.command()[-2:], ["--ish-copy", "512"])
        self.assertNotIn("--ish-roll", cfg.command())
        self.assertIn("65536", fresh)
        for block in (-1, 31, 4097):
            with self.assertRaises(ValueError):
                replace(CFG, roll=block).command()

    def test_context(self) -> None:
        validate([1]*24, 60, 100)
        for ids, limit in (([], 1), ([1], 0), ([1]*24, 61)):
            with self.assertRaises(ValueError):
                validate(ids, limit, 100)

    def test_counters(self) -> None:
        sink = io.StringIO()
        line = "ISH 1 2048 0 65536 12 4 100 90 0 1\n"
        self.assertEqual(counters((sink, io.StringIO(line)), CFG), Counters(4, 100, 90, 0, 1))
        self.assertEqual(sink.getvalue(), "ISH\n")
        for bad in ("ERR bad_request\n", line.replace("2048", "512"),
                    line.replace("100", "50"), line.replace("90 0", "90 1")):
            with self.assertRaises(RuntimeError):
                counters((sink, io.StringIO(bad)), CFG)

    def test_timings(self) -> None:
        sample = Sample((1,2,3,STOPS[0]), 9000.0, 9.0, 2.0, 4.0)
        times = timings(sample)
        self.assertEqual((times["tokens"], times["decode_tps"], times["wall_tps"]), (3, 1000, 750))
        self.assertEqual(timings(replace(sample, ids=(1,2,3,4)))["tokens"], 4)
        with self.assertRaises(ValueError):
            timings(replace(sample, first_ms=4.0))

    def test_receipts(self) -> None:
        first = fixture()
        base = replace(first, policy="base", rep=0, ids=None, answer=None)
        fast = replace(base, policy="hybrid")
        check([first,base,fast], 1, None)
        for bad in (replace(fast, copied=1), replace(fast, tokens=2), replace(fast, input=1),
                    replace(fast, id_hash="abc"), replace(fast, valid=True), replace(fast, first_diff=0)):
            with self.assertRaises(ValueError):
                check([first, base, bad], 1, None)
        with self.assertRaises(ValueError):
            check([first, fast, base], 1, None)
        with self.assertRaises(ValueError):
            durations(replace(fast, decode_tps=2000))

    def test_variations(self) -> None:
        self.assertEqual(len(VARIATIONS), 12)
        self.assertNotEqual(VARIATIONS, variations(0))
        for name, task in VARIATIONS.items():
            self.assertTrue(judge(name, task.expected + "\n"))
            self.assertFalse(judge(name, task.expected.split("\n", 1)[1]))
            self.assertFalse(judge(name, task.expected + " "))

    def test_reject_malformed_outputs(self) -> None:
        self.assertFalse(judge("call", "def channel_1("))
        self.assertFalse(functions("defchannel_1 = 3"))
        with self.assertRaises(ValueError):
            redirects('{"same":"a","same":"b"}')
        self.assertFalse(structure("[]"))
        self.assertFalse(judge("tail", "Here is your answer"))
        self.assertIsNone(judge("water", "text"))
