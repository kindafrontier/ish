from __future__ import annotations

import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from ish.chat import Think, parse_request, resume
from ish.engine import Sample, request_header
from ish.finish import Endpoint, Reply, parse
from ish.local import reasoning_reply
from ish.rolling import Configuration


class TestBudget(unittest.TestCase):
    def test_complete_partial(self) -> None:
        initial = Reply("The answer is", "computed", "length", 15, 15)
        final = Reply(" 391", "", "stop", 36, 2)
        with patch.object(Endpoint, "send", side_effect=[initial, final]) as send:
            result = Endpoint("base", "m", 20, 5, True).ask("Multiply.")
            self.assertEqual(result.text, "The answer is 391")
            self.assertEqual((result.inputs, result.outputs, result.truncated), (51, 17, False))
            self.assertTrue(result.retried)
            self.assertNotIn("computed", str(result))
            tail = send.call_args
            self.assertEqual(tail.args, ("/completions", 5))
            self.assertTrue(tail.kwargs["prompt"].endswith("<think>computed</think>The answer is"))

    def test_keep_partial(self) -> None:
        reply = Reply("Partial  ", "thinking", "length", 11, 25)
        with patch.object(Endpoint, "send", return_value=reply) as send:
            result = Endpoint("base", "m", 40, 15).ask("Question")
            self.assertTrue(result.truncated)
            self.assertEqual(result.text, "Partial")
            send.assert_called_once()
        for content, thought in (("<|role|>", "ok"), ("ok", "<think>")):
            with patch.object(Endpoint, "send", return_value=Reply(content, thought, "length", 10, 5)):
                with self.assertRaises(ValueError):
                    Endpoint("base", "m", 10, 5, True).ask("test")

    def test_sampling(self) -> None:
        self.assertEqual(request_header("hybrid", 20, None, 0.6, 42), "GEN_S hybrid 20 0.6 1 0 42")
        for seed in (-1, 2**64, True):
            with self.assertRaises(ValueError):
                request_header("hybrid", 20, None, 0.4, seed)
        with self.assertRaises(ValueError):
            request_header("hybrid", 20, None, 0, 0)
        header = request_header("hybrid", 20, None, 0.4)
        self.assertTrue(header.startswith("GEN_S hybrid 20 0.4 1 0 "))
        self.assertIn("--allow-sampling", Configuration(Path("engine"), Path("models"), 4096, 12, reasoning=True).command())
        with self.assertRaises(ValueError):
            Configuration(Path("engine"), Path("models"), 4096, 12, 32, reasoning=True).command()
        with self.assertRaises(ValueError):
            request_header("hybrid", 4, lambda *_: (), 0.2)


@unittest.skipUnless(find_spec("tokenizers"), "pip install .[fast] for local reasoning tests")
class TestReason(unittest.TestCase):
    def setUp(self) -> None:
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        self.tok = Tokenizer(WordLevel({"?": 0, "thought": 1, "</think>": 2, "done": 3}, unk_token="?"))
        self.msg = {"model": "ish", "messages": [{"role": "user", "content": "test"}], "temperature": 0.7}

    def test_round_trip(self) -> None:
        request = parse_request(self.msg, self.tok, 4096, thinking=True)
        assert isinstance(request, Think)
        for ids, text in (((1, 2, 3, 248046), "done"), ((1,), "")):
            sample = Sample(ids, 1, 1, 10, 50)
            packet = reasoning_reply(request, sample, self.tok)
            parsed = parse(json.dumps(packet).encode(), 4)
            self.assertEqual(parsed.text.strip(), text)
            self.assertEqual(parsed.outputs, len(ids))

    def test_unknown_inputs(self) -> None:
        for bad in ({"temperature": True}, {"temperature": float("nan")}, {"temperature": -0.1},
                    {"n": True}, {"stream": True}, {"stream_options": {"include_usage": 1}}):
            with self.assertRaises(ValueError):
                parse_request({**self.msg, **bad}, self.tok, 4096, thinking=True)
        body = {"model": "ish", "prompt": "raw", "max_tokens": 4, "stop": ["<|im_end|>"]}
        self.assertEqual(resume(body, self.tok, 100).limit, 4)
        for bad in ({"stop": ["stop"]}, {"max_tokens": -1}, {"stream": True}, {"temperature": 0.5}):
            with self.assertRaises(ValueError):
                resume({**body, **bad}, self.tok, 100)
