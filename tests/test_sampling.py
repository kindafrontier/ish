from __future__ import annotations

from contextlib import redirect_stderr
from dataclasses import replace
from io import StringIO
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from ish.chat import Chat, parse_request
from ish.engine import STOPS, Sample
from ish.expect import Items
from ish.fast import configuration, options
from ish.rolling import Configuration, Sampling, deliver


def parse(*argv: str) -> Configuration:
    command = ["ish-fast", "--engine", "engine", "--models", "models", *argv]
    with patch("sys.argv", command), redirect_stderr(StringIO()):
        return configuration(options())


def answer(i: int) -> Sample:
    return Sample((i, STOPS[0]), 60, 1, 2, 3)


class TestSampling(unittest.TestCase):
    def test_enable(self) -> None:
        cfg = parse("--temperature", "0.6", "--seed", "42", "--prompt", "sample", "--window", "4096")
        self.assertEqual(cfg.sampling, Sampling(0.6, 42))
        self.assertIn("--allow-sampling", cfg.command())
        self.assertIn("--ish-roll", cfg.command())
        self.assertNotIn("--allow-sampling", replace(cfg, sampling=None).command())
        with self.assertRaises(ValueError):
            replace(cfg, roll=0, copy=512).command()

    def test_invalid(self) -> None:
        for bad in (("--seed", "13"), ("--temperature", "2.1"), ("--allow-sampling",),
                    ("--temperature", "nan"), ("--temperature", "1", "--seed", "-1"),
                    ("--temperature", "0.6", "--check")):
            with self.assertRaises(SystemExit):
                parse("--prompt", "x", *bad)
        for bad in (("--edit", "a", "--instruction", "b", "--temperature", "0.5"),
                    ("--serve", "8100", "--allow-sampling", "--reasoning"),
                    ("--suite", "q.json", "--temperature", "0.6")):
            with self.assertRaises(SystemExit):
                parse(*bad)

    def test_retry_uses_original_seed(self) -> None:
        cfg = Configuration(Path("engine"), Path("models"), 4096, 12, roll=2048, sampling=Sampling(0.5, 41))
        pipes = StringIO(), StringIO("ISH 1 2048 0 4096 12 0 0 0 0 0\n")
        tok = Mock()
        tok.decode.side_effect = ["[1]", "[1,2]"]
        with patch("ish.rolling.generate", side_effect=[answer(3),answer(4)]) as generate:
            job = deliver(pipes, cfg, [10], 4, tok, Items(2))
            self.assertEqual((job.mode, job.valid), ("base", True))
            for call in generate.call_args_list:
                self.assertEqual((call.kwargs["temperature"], call.kwargs["seed"]), (0.5,41))

    def test_seeded_requests(self) -> None:
        tok = Mock()
        tok.encode.return_value.ids = [1]
        request = {"model": "ish", "messages": [{"role": "user", "content": "Hi"}], "temperature": 0.6}
        for thinking in (True, False):
            for seed in (0, 43, 2**64-1):
                job = parse_request({**request, "seed": seed}, tok, 4096, thinking, not thinking)
                self.assertEqual(job.seed, seed)
            for bad in (-1, True, 0.2, "3", 2**64):
                with self.assertRaises(ValueError):
                    parse_request({**request, "seed": bad}, tok, 4096, thinking, not thinking)
        with self.assertRaisesRegex(ValueError, "temperature"):
            parse_request({**request, "seed": 0, "temperature": 0}, tok, 4096, sampling=True)

    def test_streamed_choice(self) -> None:
        tok = Mock()
        tok.encode.return_value.ids = [1]
        payload = {"model":"ish","messages":[{"role":"user","content":"Hi"}],"stream":True,"temperature":0.6}
        reply = parse_request(payload, tok, 4096, sampling=True)
        self.assertIsInstance(reply, Chat)
        self.assertEqual(reply.temperature, 0.6)
        with self.assertRaises(ValueError):
            parse_request(payload, tok, 4096)
