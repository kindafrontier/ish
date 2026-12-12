from __future__ import annotations

import io
import sys
import tempfile
import unittest
from pathlib import Path

from ish.engine import encode_draft, generate
from ish.table import infer, read_table, render

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"benchmarks"))
from transforms import generate as conversions, valid

ROWS = (("z", "zinc"), ("k", "kiwi"), ("{y}", r"pe\ar"), ("α", "чай"))


class TestTable(unittest.TestCase):
    def test_literal_fields(self) -> None:
        line = "<zinc>z = zinc</zinc>\n"
        answer = "".join(f"<{b}>{a} = {b}</{b}>\n" for a, b in ROWS)
        self.assertEqual(render(line, ROWS), answer)
        self.assertEqual(infer("HEADER\n"+answer[:50], ROWS), "HEADER\n"+answer)

    def test_requires_examples(self) -> None:
        for text in ("", "zinc\n", "zinc\nkiwi", "zinc\nmelon\n", "zinc\nkiwi\nother"):
            self.assertEqual(infer(text, ROWS), "")
        self.assertEqual(infer("zinc\nkiwi\n", ROWS), "zinc\nkiwi\npe\\ar\nчай\n")

    def test_csv(self) -> None:
        with tempfile.TemporaryDirectory() as base:
            path = Path(base) / "sample.csv"
            path.write_text('a,b\r\n"x,y",a\r\nx,b\r\ny,c\r\n')
            self.assertEqual(read_table(path)[1][0], ("x,y", "a"))
            for data in ("", "a,b\na\nb\nc\n", "a\na\nb\n", "a\na\nb\n<|im_end|>\n"):
                path.write_text(data)
                with self.assertRaises(ValueError):
                    read_table(path)

    def test_scores(self) -> None:
        jsonl, insert, links, html = conversions(count=4)
        encoded = '\n'.join('{"sku":"%s","store":"%s","stock":%s}' % row for row in jsonl.rows)
        ops = "\n".join("INSERT INTO inventory(sku,store,stock) VALUES ('%s','%s',%s);" % r for r in insert.rows)
        listing = "\n".join("- [%s](/docs/%s)" % row for row in links.rows)
        options = "\n".join(f'<option value="{n}">{s}</option>' for s, n in html.rows)
        for task, text in zip((jsonl, insert, links, html), (encoded, ops, listing, options), strict=True):
            self.assertTrue(valid(text, task))
            self.assertFalse(valid(text+"\n"+text, task))
            self.assertFalse(valid("\n".join(reversed(text.splitlines())), task))
        self.assertFalse(valid(encoded.replace('{"sku"', '{"sku":"wrong","sku"'), jsonl))
        self.assertFalse(valid(ops.upper(), insert))


class TestWire(unittest.TestCase):
    def test_offer(self) -> None:
        source = io.StringIO("T 5\nD 38\nT 6,8\nD 35\nT 9\nDONE 4 0 0 0\n")
        sink = io.StringIO()
        samples = []
        def reply(seen: tuple[int, ...], cap: int) -> tuple[int, ...] | None:
            samples.append((seen, cap))
            return (6, 7) if len(seen) == 1 else None
        got = generate((sink, source), "hybrid", [19], 40, propose=reply)
        self.assertEqual(got.ids, (5, 6, 8, 9))
        self.assertEqual(samples, [((5,), 38), ((5, 6, 8), 35)])
        self.assertEqual(sink.getvalue().splitlines(), ["GEN_O hybrid 40 248044,248046 19", "6 7", "-"])

    def test_invalid_drafts_drain(self) -> None:
        for packet in ((1, 2, 3), (-1,), (248320,), (False,)):
            with self.assertRaises(ValueError):
                encode_draft(packet, 2)
        self.assertEqual(encode_draft((), 2), "")
        sink = io.StringIO()
        source = io.StringIO("T 1\nD 32\nT 6\nDONE 2 0 0 0\nT 9\nDONE 1 0 0 0\n")
        with self.assertRaises(ValueError):
            generate((sink, source), "hybrid", [5], 36, propose=lambda *_: (-1,))
        self.assertTrue(sink.getvalue().endswith("-\n"))
        self.assertEqual(generate((sink, source), "nospec", [1], 10).ids, (9,))
