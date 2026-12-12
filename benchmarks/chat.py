"""Time complete chat requests over loopback, including tokenization and response parsing."""
from __future__ import annotations

import argparse
import json
from contextlib import closing
from dataclasses import asdict, dataclass
from hashlib import sha256
from http.client import HTTPConnection, HTTPResponse
from pathlib import Path
from time import perf_counter

from tokenizers import Tokenizer

from cases import STRUCT, checked, validate


@dataclass(frozen=True, slots=True)
class Response:
    content: str
    prompt: int
    output: int
    first_ms: float | None
    fragments: int


def streamed(parts: list[str], first: float | None, stats: dict[str, int] | None, reason: str) -> Response:
    if not (stats and first and reason == "stop"):
        raise RuntimeError("Invalid completion")
    return Response("".join(parts), stats["prompt_tokens"], stats["completion_tokens"], first, len(parts))


def read_events(res: HTTPResponse, start: float) -> Response:
    parts: list[str] = []
    first, stats, reason = None, None, ""
    for row in res:
        if row == b"data: [DONE]\n":
            break
        if not row.strip():
            continue
        packet = json.loads(row.removeprefix(b"data: "))
        if not packet["choices"]:
            stats = packet["usage"]
            continue
        choice = packet["choices"][0]
        if text := choice["delta"].get("content"):
            first = first or (perf_counter() - start) * 1000
            parts.append(text)
        reason = choice["finish_reason"]
    else:
        raise RuntimeError("Missing end of stream")
    return streamed(parts, first, stats, reason)


def read_reply(res: HTTPResponse) -> Response:
    packet = json.load(res)
    stats, choice = packet["usage"], packet["choices"][0]
    if choice["finish_reason"] != "stop":
        raise RuntimeError("Incomplete response")
    return Response(choice["message"]["content"], stats["prompt_tokens"], stats["completion_tokens"], None, 1)


def complete(port: int, prompt: str, stream: bool) -> tuple[Response, float]:
    payload = {"model": "ish", "max_tokens": 8192, "temperature": 0,
               "messages": [{"role": "user", "content": prompt}], "stream": stream}
    if stream:
        payload["stream_options"] = {"include_usage": True}
    start = perf_counter()
    with closing(HTTPConnection("127.0.0.1", port, timeout=60)) as client:
        client.request("POST", "/v1/chat/completions", json.dumps(payload), {"Content-Type": "application/json"})
        with client.getresponse() as res:
            if res.status != 200:
                raise RuntimeError(f"HTTP {res.status}")
            value = read_events(res, start) if stream else read_reply(res)
    return value, (perf_counter() - start)*1000


def prompt_from(asset: Path, tok: Tokenizer) -> str:
    ids = list(map(int, checked(asset, STRUCT).strip().split(",")))
    text = tok.decode(ids, skip_special_tokens=False)
    return text.split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("Expected a positive repeat count")
    tok = Tokenizer.from_file(str(args.tokenizer))
    prompt = prompt_from(args.asset, tok)
    complete(args.port, "Reply with the word Ready.", False)
    reference = None
    for rep in range(args.repeat):
        for stream in (False, True)[::1 if rep % 2 == 0 else -1]:
            reply, ms = complete(args.port, prompt, stream)
            if not validate("struct", reply.content):
                raise RuntimeError("Invalid JSON result")
            reference = reference or reply.content
            if reply.content != reference:
                raise RuntimeError("Responses differ")
            info = asdict(reply)
            digest = sha256(info.pop("content").encode()).hexdigest()
            # The chat API reports the model's final stop token in usage.
            visible = reply.output - 1
            print(json.dumps({**info, "rep": rep, "stream": stream, "elapsed_ms": ms,
                              "wall_tps": 1000*visible/ms, "sha256": digest}), flush=True)


if __name__ == "__main__":
    main()
