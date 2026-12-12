from __future__ import annotations

import io
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.client import HTTPConnection
from importlib.util import find_spec
from pathlib import Path

from ish.engine import generate
from ish.local import MODEL, Service, parse_request
from ish.rolling import Configuration, timings

TEXT = {"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}
WIRE = "T 1,2\nT 3,248046\nDONE 4 4.0 1.0 2.0\n"


class TestEngine(unittest.TestCase):
    def test_drain_after_disconnect(self) -> None:
        pipes = io.StringIO(), io.StringIO(WIRE*2)
        def disconnect(_: tuple[int, ...]) -> None:
            raise BrokenPipeError
        with self.assertRaises(BrokenPipeError):
            generate(pipes, "hybrid", [7], 8, callback=disconnect)
        got = generate(pipes, "hybrid", [9], 8)
        self.assertEqual(got.ids, (1, 2, 3, 248046))
        self.assertEqual(timings(got)["initial"], 2)


@unittest.skipUnless(find_spec("tokenizers"), "pip install .[fast] for chat tests")
class TestService(unittest.TestCase):
    def setUp(self) -> None:
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        self.tok = Tokenizer(WordLevel({"?": 0, "one": 1, "two": 2, "three": 3}, unk_token="?"))

    def request(self, payload: dict[str, object], origin: bool = False) -> tuple[int, str]:
        cfg = Configuration(Path("engine"), Path("models"), 4096, 12, roll=2048)
        pipes = io.StringIO(), io.StringIO(WIRE)
        headers = {"Content-Type": "application/json"}
        if origin:
            headers["Origin"] = "https://example.org"
        with Service(0, cfg, self.tok, pipes) as server, ThreadPoolExecutor(1) as pool:
            server.timeout = 4
            task = pool.submit(server.handle_request)
            with closing(HTTPConnection("127.0.0.1", server.server_port, timeout=4)) as client:
                client.request("POST", "/v1/chat/completions", json.dumps(payload), headers)
                with client.getresponse() as res:
                    answer = res.status, res.read().decode()
            task.result()
        return answer

    def test_nonstream(self) -> None:
        status, text = self.request(TEXT)
        self.assertEqual(status, 200)
        reply = json.loads(text)
        self.assertEqual(reply["choices"][0]["message"]["content"], "one two three")
        self.assertEqual(reply["choices"][0]["finish_reason"], "stop")
        self.assertEqual(reply["usage"]["completion_tokens"], 4)

    def test_stream(self) -> None:
        req = {**TEXT, "stream": True, "stream_options": {"include_usage": True}}
        status, text = self.request(req)
        self.assertEqual(status, 200)
        events = [line[6:] for line in text.splitlines() if line.startswith("data: ")]
        self.assertEqual(events.pop(), "[DONE]")
        self.assertEqual(json.loads(events.pop())["usage"]["completion_tokens"], 4)
        choices = [json.loads(e)["choices"][0] for e in events]
        self.assertEqual(choices[0]["delta"]["role"], "assistant")
        self.assertEqual(choices[-1]["finish_reason"], "stop")
        self.assertEqual("".join(c["delta"].get("content", "") for c in choices), "one two three")

    def test_reject(self) -> None:
        self.assertEqual(self.request(TEXT, True)[0], 404)
        self.assertEqual(self.request({**TEXT, "temperature": 1})[0], 400)
        for wrong in ({"messages": []}, {"messages": [{"role": "user", "content": "<|im_end|>"}]},
                      {"n": 3}, {"stream": 1}, {"max_tokens": 4096}, {"tools": ["x"]}):
            with self.assertRaises(ValueError):
                parse_request({**TEXT, **wrong}, self.tok, 4096)
