from __future__ import annotations

import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from ish.fast import options
from ish.lines import complete_file, constraints, generate_file
from ish.rolling import Configuration

CFG = Configuration(Path("engine"), Path("models"), 1024, 12, 2048)
INFO = "ISH 1 2048 0 1024 12 0 0 0 0 0\n"
OUTPUT = "T 12,198,13,198,14,248046\nDONE 6 1 500 1\n" + INFO + "LINES 3 0 1\n"


class LineTests(unittest.TestCase):
    def test_protocol(self) -> None:
        sink = io.StringIO()
        tok = Mock()
        tok.decode.return_value = "a\nb\nc"
        run = generate_file((sink, io.StringIO(OUTPUT)), CFG, [3,4], 8, tok, 3)
        self.assertTrue(run.delivered)
        self.assertEqual((run.extended,run.closed), (0,1))
        self.assertEqual(sink.getvalue(), "GEN_L 3 hybrid 8 248044,248046 3,4\nISH\nLINES\n")

    def test_counters(self) -> None:
        for bad in ["", "LINES 9 1 1", "LINES 3 1 0", "LINES 3 0 2", "LINES 3 -1 0"]:
            with self.assertRaises(RuntimeError):
                constraints((io.StringIO(), io.StringIO(bad)), 3)

    def test_withhold(self) -> None:
        tok = Mock()
        tok.decode.return_value = "a\n \nc"
        out = io.StringIO()
        with patch("ish.lines.resident") as engine, redirect_stdout(out), redirect_stderr(io.StringIO()):
            engine.return_value.__enter__.return_value = (io.StringIO(),io.StringIO(INFO+"LINES 0 0 0\n"+OUTPUT))
            with self.assertRaises(SystemExit):
                complete_file(CFG, [3,4], 8, tok, 3)
        self.assertEqual(out.getvalue(), "")

    def test_options(self) -> None:
        cmd = ["ish-fast","--prompt","rows","--engine","e","--models","m","--constrain-lines"]
        for extra in [["2"], ["4","--limit","3"], ["4","--check"], ["4","--temperature","0.6"],
                      ["4","--expect-lines","4"]]:
            with patch("sys.argv",cmd+extra), self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                options()
        with patch("sys.argv",cmd+["4"]):
            self.assertEqual(options().constrain_lines,4)
