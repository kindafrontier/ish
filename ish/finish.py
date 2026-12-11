"""Reserve part of a Qwen4 generation budget to finish a truncated thought."""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from time import perf_counter
from urllib.request import HTTPRedirectHandler, Request, build_opener


@dataclass(frozen=True, slots=True)
class Reply:
    text: str
    thought: str
    reason: str
    inputs: int
    outputs: int


@dataclass(frozen=True, slots=True)
class Answer:
    text: str
    retried: bool
    inputs: int
    outputs: int
    seconds: float


def counts_valid(inputs: int, outputs: int, limit: int) -> bool:
    return type(inputs) is int and type(outputs) is int and inputs >= 0 and 0 <= outputs <= limit


def parse(raw: bytes, limit: int) -> Reply:
    data = json.loads(raw)
    choice = data["choices"][0]
    message = choice.get("message", {})
    text = message.get("content") or choice.get("text") or ""
    thought = message.get("reasoning_content") or message.get("reasoning") or ""
    usage = data["usage"]
    inputs, outputs = usage["prompt_tokens"], usage["completion_tokens"]
    valid = counts_valid(inputs, outputs, limit)
    if not all((valid, isinstance(text, str), isinstance(thought, str))):
        raise ValueError("Invalid content or token counts")
    if text.lstrip().startswith("<think>"):
        thought, closed, text = text.lstrip()[7:].partition("</think>")
        if closed:
            thought = ""
    return Reply(text.strip(), thought, choice["finish_reason"], inputs, outputs)


class NoRedirect(HTTPRedirectHandler):
    """Keep credentials and reasoning on the configured endpoint."""
    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


@dataclass(frozen=True, slots=True)
class Endpoint:
    base: str
    model: str
    budget: int = 10000
    reserve: int = 384

    def send(self, path: str, limit: int, **fields: object) -> Reply:
        payload = {"model": self.model, "max_tokens": limit, **fields}
        req = Request(self.base.rstrip("/") + path, json.dumps(payload).encode(),
                      {"Content-Type": "application/json"})
        if key := os.environ.get("ISH_API_KEY"):
            req.add_unredirected_header("Authorization", f"Bearer {key}")
        with build_opener(NoRedirect()).open(req, timeout=180) as response:
            return parse(response.read(8_000_001), limit)

    def ask(self, prompt: str, temperature: float = 0.0) -> Answer:
        if not 0 <= self.reserve < self.budget or not prompt.strip() or "<|" in prompt:
            raise ValueError("Expected plain prompt and 0 <= reserve < budget")
        start = perf_counter()
        head = self.send("/chat/completions", self.budget - self.reserve, temperature=temperature,
                         messages=[{"role": "user", "content": prompt}])
        if any((not self.reserve, head.text, head.reason != "length", not head.thought.strip())):
            return Answer(head.text, False, head.inputs, head.outputs, perf_counter() - start)
        if any(marker in head.thought for marker in ("<|", "</think>", "<think>")):
            raise ValueError("Unexpected control token in reasoning")
        prefix = answer_prefix(prompt)
        continuation = ("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
                        f"<|im_start|>user\n{prompt}<|im_end|>\n"
                        f"<|im_start|>assistant\n<think>{head.thought}</think>{prefix}")
        tail = self.send("/completions", self.reserve, prompt=continuation,
                         temperature=0.0, skip_special_tokens=False, stop=["<|im_end|>"])
        final = (prefix + tail.text) if tail.text else ""
        return Answer(final, True, head.inputs + tail.inputs, head.outputs + tail.outputs,
                      perf_counter() - start)


def answer_prefix(prompt: str) -> str:
    instruction = prompt.rsplit("\n\n", 1)[-1][-240:]
    if "ANSWER: X" in instruction:
        return "ANSWER:"
    if r"\boxed{" in instruction:
        return r"\boxed{"
    return ""


def options() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--budget", type=int, default=10000)
    parser.add_argument("--reserve", type=int, default=384)
    return parser


def main() -> None:
    parser = options()
    parser.add_argument("prompt")
    args = parser.parse_args()
    result = Endpoint(args.base, args.model, args.budget, args.reserve).ask(args.prompt)
    print(json.dumps(asdict(result)))
    if not result.text:
        raise SystemExit(2)
