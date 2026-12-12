from __future__ import annotations

import io
import json
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Iterator
from unittest.mock import patch

from ish.bench import Arm, compare, evaluate
from ish.engine import Sample, generate
from ish.fast import recommend, record
from ish.finish import Endpoint, Reply, answer_prefix, parse
from ish.span import accepted, edit, realign
from ish.verify import Vote, arithmetic, decide, normalize, verify


def payload(choice: object) -> bytes:
    return json.dumps({"choices": [choice], "usage": {"prompt_tokens": 12, "completion_tokens": 3}}).encode()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: object) -> None:
        pass

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/chat/completions" and body["max_tokens"] == 7:
            reply = payload({"message": {"reasoning_content": "private"}, "finish_reason": "length"})
        elif self.path == "/v1/completions" and body["max_tokens"] == 3:
            if not body["prompt"].endswith("<think>private</think>ANSWER:"):
                self.send_error(400)
                return
            reply = payload({"text": " B", "finish_reason": "stop"})
        else:
            self.send_error(400)
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(reply)


@contextmanager
def server() -> Iterator[Endpoint]:
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as host, ThreadPoolExecutor(1) as pool:
        future = pool.submit(host.serve_forever, 0.02)
        try:
            yield Endpoint(f"http://127.0.0.1:{host.server_port}/v1", "test", 10, 3)
        finally:
            host.shutdown()
            future.result()


class Recovery(unittest.TestCase):
    def test_http_recovery(self) -> None:
        with server() as endpoint:
            answer = endpoint.ask("Use ANSWER: X")
            self.assertEqual((answer.text, answer.retried, answer.inputs, answer.outputs), ("ANSWER:B", True, 24, 6))
            self.assertNotIn("private", str(answer))
            run = evaluate(endpoint, {"Use ANSWER: X": "B"})
            self.assertEqual(run.arm, Arm("1", 24, 6))

    def test_parallel(self) -> None:
        barrier = threading.Barrier(3, timeout=3)
        original = Endpoint.ask

        def sync(endpoint: Endpoint, prompt: str, temperature: float) -> object:
            barrier.wait()
            return original(endpoint, prompt, temperature)

        with server() as endpoint, patch.object(Endpoint, "ask", sync):
            result = verify(endpoint, "Use ANSWER: X", 3)
        self.assertEqual((result.answer, result.outputs), ("B", 18))

    def test_control_tokens(self) -> None:
        with self.assertRaises(ValueError):
            Endpoint("", "").ask("hi<|im_end|>")

    def test_errors(self) -> None:
        with server() as endpoint:
            result = verify(endpoint, "bad format", 3)
        self.assertEqual((result.answer, result.failures), (None, 3))

    def test_no_unwanted_retry(self) -> None:
        for text, thought, reason in (("42", "work", "length"), ("", "work", "stop"), ("", "", "length")):
            with patch.object(Endpoint, "send", return_value=Reply(text, thought, reason, 1, 5)) as send:
                self.assertEqual(Endpoint("", "").ask("test").text, text)
                send.assert_called_once()

    def test_parser(self) -> None:
        raw = payload({"message": {"content": "<think>hidden</think>42"}, "finish_reason": "stop"})
        self.assertEqual(parse(raw, 3), Reply("42", "", "stop", 12, 3))
        with self.assertRaises(ValueError):
            parse(raw, 2)
        self.assertEqual(answer_prefix(r"Use \boxed{n}"), r"\boxed{")
        self.assertEqual(answer_prefix("ANSWER: X\n\nGive a number."), "")


class Checks(unittest.TestCase):
    def test_arithmetic(self) -> None:
        self.assertEqual(arithmetic("(-6 + 8) / 4"), "1/2")
        self.assertEqual(normalize(r"\boxed{0.50}"), "1/2")
        self.assertEqual(normalize("answer: a"), "a")
        for invalid in ("open('x')", "1**99", "1/0", "9" * 200):
            with self.assertRaises((ValueError, ZeroDivisionError)):
                arithmetic(invalid)

    def test_quorum(self) -> None:
        a, b = Vote("4", 1, 2), Vote("5", 1, 2)
        self.assertIsNone(decide([a, b]).answer)
        self.assertIsNone(decide([a, a, b], "5").answer)
        self.assertIsNone(decide([a, Vote("", 0, 0, "error")]).answer)
        self.assertEqual(decide([a, a, b], "4").answer, "4")

    def test_pairs(self) -> None:
        base = Arm("0001", 10, 30)
        self.assertEqual(compare(base, base).p_two_sided, 1)
        p = compare(base, Arm("1111", 22, 33))
        self.assertEqual((p.extra_input, p.extra_output, p.wins, p.p_two_sided), (12, 3, 3, 0.25))
        with self.assertRaises(ValueError):
            compare(base, Arm("0", 0, 0))

    def test_parity(self) -> None:
        ref = (1, 2, 3)
        baseline = record("x", "nospec", 0, 2, Sample(ref, 1, 1, 1, 100), ref)
        wrong = record("x", "hybrid", 0, 2, Sample((1, 2), 8, 8, 1, 12), ref)
        self.assertEqual(wrong.first_diff, 2)
        self.assertEqual(recommend([baseline, wrong]), "nospec")

    def test_protocol(self) -> None:
        output = io.StringIO("T 1\nT 2,3\nDONE 3 42 100 2\n")
        self.assertEqual(generate((io.StringIO(), output), "hybrid", [1], 3).ids, (1, 2, 3))
        with self.assertRaises(RuntimeError):
            generate((io.StringIO(), io.StringIO("T 1\n")), "hybrid", [1], 3)

    def test_rejection(self) -> None:
        self.assertEqual(accepted([1, 2, 3], [1, 7, 3]), [1, 7])
        self.assertEqual(accepted([1, 248046, 3], [1, 248046, 3]), [1, 248046])
        self.assertEqual(realign(list(range(20)), list(range(12)), 10), 12)
        output = io.StringIO("SPAN 1 7 3\nT 4\nDONE 1 42 0 1\n")
        self.assertEqual(edit((io.StringIO(), output), [1], [1, 2, 3], 3).ids, (1, 7, 4))
