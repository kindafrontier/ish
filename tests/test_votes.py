from __future__ import annotations

import unittest
from unittest.mock import patch

from ish.bench import paired
from ish.finish import Answer, Endpoint
from ish.verify import Vote, collect, decide, normalize, verify

MODEL = Endpoint("http://127.0.0.1", "ish", 200, 40)


class TestConsensus(unittest.TestCase):
    def test_quorum(self) -> None:
        answer = Answer("391", False, 7, 9, 0.1)
        with patch.object(Endpoint, "ask", return_value=answer):
            result = verify(MODEL, "q", 5, "17*23", 1)
        self.assertEqual((result.requested, result.attempted, result.answer), (5, 3, "391"))
        self.assertEqual((result.inputs, result.outputs), (21, 27))
        votes = [Vote("391", 1, 2)]*2
        self.assertIsNone(decide(votes, requested=5).answer)

    def test_impossible(self) -> None:
        answers = collect(lambda i: Vote(str(i), 1, 1), 7, 1, None)
        self.assertEqual(len(answers), 5)
        votes = collect(lambda _: Vote("2", 1, 1), 5, 1, "3")
        self.assertEqual(len(votes), 3)
        self.assertIsNone(decide(votes, "3", 5).answer)
        for width in (0, 6):
            with self.assertRaises(ValueError):
                verify(MODEL, "q", 5, workers=width)

    def test_exclude_truncation(self) -> None:
        votes = [Vote("9", 1, 1), Vote("9", 1, 1, truncated=True), Vote("", 0, 0, "bad")]
        result = decide(votes)
        self.assertIsNone(result.answer)
        self.assertEqual((result.failures, result.blanks, result.truncated), (1, 0, 1))
        self.assertEqual((result.inputs, result.votes), (2, {"9": 1}))

    def test_fractions(self) -> None:
        for text in (r"\boxed{\frac{1}{2}}", "#### 0.5", "ANSWER: 0.500", r"\dfrac{2}{4}"):
            self.assertEqual(normalize(text), "1/2")
        self.assertEqual(normalize("#### -12,345"), "-12345")
        self.assertEqual(normalize("1,23"), "1,23")

    def test_balanced_order(self) -> None:
        seen = []
        def ask(endpoint: Endpoint, prompt: str) -> Answer:
            seen.append((endpoint.reserve, prompt))
            return Answer("1", False, 42, 20, 0.1, prompt == "b" and bool(endpoint.reserve))
        with patch.object(Endpoint, "ask", ask):
            standard, finish = paired(MODEL, {"a": "1", "b": "1"})
        self.assertEqual(seen, [(0, "a"), (40, "a"), (40, "b"), (0, "b")])
        self.assertEqual((standard.arm.scores, finish.arm.scores, finish.truncated), ("11", "10", 1))
