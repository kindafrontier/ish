"""Reserve part of a Qwen4 generation budget to finish a truncated thought."""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from time import perf_counter
from urllib.error import HTTPError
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
    truncated: bool = False


def counts_valid(inputs: int, outputs: int, limit: int) -> bool:
    return type(inputs) is int and type(outputs) is int and inputs >= 0 and 0 <= outputs <= limit


def visible(value: object) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("Expected text or null")
    return value


def parse(raw: bytes, limit: int) -> Reply:
    data = json.loads(raw)
    choice = data["choices"][0]
    message = choice.get("message", {})
    if not isinstance(message, dict):
        raise ValueError("Invalid message")
    text = visible(message.get("content")) or visible(choice.get("text"))
    thought = visible(message.get("reasoning_content")) or visible(message.get("reasoning"))
    usage = data["usage"]
    inputs, outputs = usage["prompt_tokens"], usage["completion_tokens"]
    if not counts_valid(inputs, outputs, limit):
        raise ValueError("Invalid token counts")
    if text.lstrip().startswith("<think>"):
        thought, _, text = text.lstrip()[7:].partition("</think>")
    reason = choice["finish_reason"]
    return Reply(text, thought if reason == "length" else "", reason, inputs, outputs)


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
    complete_partial: bool = False

    def send(self, path: str, limit: int, **fields: object) -> Reply:
        payload = {"model": self.model, "max_tokens": limit, **fields}
        req = Request(self.base.rstrip("/") + path, json.dumps(payload).encode(),
                      {"Content-Type": "application/json"})
        if key := os.environ.get("ISH_API_KEY"):
            req.add_unredirected_header("Authorization", f"Bearer {key}")
        try:
            with build_opener(NoRedirect()).open(req, timeout=180) as response:
                raw = response.read(8_000_001)
        except HTTPError as exc:
            exc.close()
            raise
        if len(raw) > 8_000_000:
            raise ValueError("Response exceeds 8 MB")
        return parse(raw, limit)

    def ask(self, prompt: str, temperature: float = 0.0) -> Answer:
        if not all((0 <= self.reserve < self.budget, prompt.strip(), "<|" not in prompt)):
            raise ValueError("Expected plain prompt and 0 <= reserve < budget")
        start = perf_counter()
        head = self.send("/chat/completions", self.budget - self.reserve, temperature=temperature,
                         messages=[{"role": "user", "content": prompt}])
        partial = bool(head.text.strip())
        cutoff = head.reason == "length"
        if not all((self.reserve, cutoff, head.thought.strip(), self.complete_partial or not partial)):
            return Answer(head.text.strip(), False, head.inputs, head.outputs, perf_counter() - start, cutoff)
        if any(marker in head.thought + head.text for marker in ("<|", "</think>", "<think>")):
            raise ValueError("Unexpected control token in response")
        prefix = head.text if partial else answer_prefix(prompt)
        continuation = ("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
                        f"<|im_start|>user\n{prompt}<|im_end|>\n"
                        f"<|im_start|>assistant\n<think>{head.thought}</think>{prefix}")
        tail = self.send("/completions", self.reserve, prompt=continuation,
                         temperature=0.0, skip_special_tokens=False, stop=["<|im_end|>"])
        return Answer(combine(prefix, tail.text, partial), True, head.inputs + tail.inputs, head.outputs + tail.outputs,
                      perf_counter() - start, tail.reason == "length")


def combine(prefix: str, suffix: str, partial: bool) -> str:
    if partial:
        return (prefix + suffix).strip()
    return (prefix + suffix.strip()).strip() if suffix.strip() else ""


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
    parser.add_argument("--complete-partial", action="store_true", help="Also continue a cut-off visible answer")
    return parser


def endpoint_for(args: argparse.Namespace) -> Endpoint:
    return Endpoint(args.base, args.model, args.budget, args.reserve, args.complete_partial)


def main() -> None:
    parser = options()
    parser.add_argument("prompt")
    args = parser.parse_args()
    result = endpoint_for(args).ask(args.prompt)
    print(json.dumps(asdict(result)))
    if not result.text:
        raise SystemExit(2)
