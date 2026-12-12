"""Check the edits against the requested changes without running generated code."""
from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path


from ish.engine import command, generate, resident
from ish.fast import encode
from ish.span import edit

REPLACE = {
    "class": ("Pair", "Comparison"),
    "message": ("Expected nonempty binary score strings", "Invalid score data"),
    "fraction": ("from math import", "from fractions import Fraction\nfrom math import"),
    "rename": ("def generate(", "def decode("),
    "timeout": ("wait(timeout=5)", "wait(timeout=10)"),
    "stops": ("STOPS", "EOS_IDS"),
    "error": ("Unexpected engine response", "Invalid engine reply"),
    "imports": ("import subprocess", "import subprocess\nimport sys"),
}


def valid(name: str, original: str, updated: str) -> bool:
    if name in REPLACE:
        return updated == original.replace(*REPLACE[name])
    if name == "tail":
        original = original.replace("p95_seconds", "p90_seconds").replace("0.95", "0.90")
    expected = ast.parse(original)
    actual = ast.parse(updated)
    if name == "precision":
        target = original.replace("first_ms", "first_s").replace("elapsed_ms", "elapsed_s")
        expected = ast.parse(target.replace(" * 1000", ""))
    if name == "docs":
        for node in (n for n in ast.walk(actual) if isinstance(n, ast.FunctionDef)):
            doc = ast.get_docstring(node, clean=False)
            if not doc or "\n" in doc:
                return False
            node.body.pop(0)
    return ast.dump(expected) == ast.dump(actual)


def main() -> None:
    from tokenizers import Tokenizer

    engine, models, prompts = map(Path, sys.argv[1:])
    tok = Tokenizer.from_file(str(models / "tokenizer-compat/tokenizer.json"))
    with resident(command(engine, models, 12)) as pipes:
        for name, text in json.loads(prompts.read_text()).items():
            fenced = text.split("\n\n", 1)[1]
            draft = tok.encode(fenced, add_special_tokens=False).ids + [248046]
            prompt = encode(models, text)
            greedy = generate(pipes, "nospec", prompt, 1152).ids
            span = edit(pipes, prompt, draft, 1152).ids
            for mode, ids in (("nospec", greedy), ("span", span)):
                output = tok.decode(ids).strip().removeprefix("```python\n").removesuffix("```").strip()
                original = fenced.removeprefix("```python\n").removesuffix("```").strip()
                digest = hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()
                print(json.dumps(dict(task=name, mode=mode, sha256=digest,
                                      passed=valid(name, original, output))), flush=True)


if __name__ == "__main__":
    main()
