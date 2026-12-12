from __future__ import annotations

import io
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from ish.engine import STOPS, Sample
from ish.expect import Items, Lines, matches
from ish.rolling import Configuration, Delivery, deliver


def sample(value: int, stop: bool = True) -> Sample:
    ids = (value, STOPS[0]) if stop else (value,)
    return Sample(ids, 50, 1, 1, 2)


class TestExpect(unittest.TestCase):
    def test_count(self) -> None:
        self.assertTrue(matches(Lines(2), "a\r\nb\n"))
        for text in ("a\n", "a\n\nb", "a\n \n", "a\nb\n\n"):
            self.assertFalse(matches(Lines(2), text))
        self.assertTrue(matches(Items(2), '[null, {"v": ["a", "b"]}]'))
        for text in ('[1,NaN]', '[1,Infinity]', '[[1,2]]', '1,2', '["a",2]xx', '{}', 'x'):
            self.assertFalse(matches(Items(2), text))

    def attempt(self, samples: list[Sample], check: bool = False) -> Delivery:
        cfg = Configuration(Path("engine"), Path("models"), 4096, 12, roll=2048)
        pipes = io.StringIO(), io.StringIO("ISH 1 2048 0 4096 12 0 0 0 0 0\n")
        tok = Mock()
        tok.decode.side_effect = lambda ids: "[1,2]" if ids[0] == 2 else "[1]"
        with patch("ish.rolling.generate", side_effect=samples) as gen:
            result = deliver(pipes, cfg, [3], 4, tok, Items(2), check=check)
            self.assertEqual(gen.call_count, len(samples))
            self.assertEqual(gen.call_args.args[1], result.mode)
            return result

    def test_retry(self) -> None:
        self.assertTrue(self.attempt([sample(2)]).valid)
        self.assertEqual(self.attempt([sample(1),sample(2)]).mode, "base")
        self.assertTrue(self.attempt([sample(2,False),sample(2)]).valid)
        self.assertFalse(self.attempt([sample(1),sample(2,False)]).valid)
        self.assertFalse(self.attempt([sample(1),sample(1)]).valid)

    def test_full_check_takes_precedence(self) -> None:
        result = self.attempt([sample(2),sample(1)], check=True)
        self.assertEqual(result.mode, "nospec")
        self.assertFalse(result.valid)
