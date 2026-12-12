"""Single-request local inference. No prompt logging or request batching."""
from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from time import time
from typing import TYPE_CHECKING, assert_never
from uuid import uuid4

from .chat import MODEL, Chat, Inference, Resume, Think, parse_request, resume
from .engine import STOPS, Sample, generate, resident
from .rolling import Configuration, Pipes, counters

if TYPE_CHECKING:
    from tokenizers import Tokenizer

def usage(chat: Inference, sample: Sample) -> dict[str, int]:
    n, m = len(chat.ids), len(sample.ids)
    return {"prompt_tokens": n, "completion_tokens": m, "total_tokens": n+m}


def packet(chat: Chat, uid: str, created: int, text: str, finish: str | None) -> dict[str, object]:
    kind = "chat.completion.chunk" if chat.stream else "chat.completion"
    key = "delta" if chat.stream else "message"
    message = {"content": text} if text else {}
    if not chat.stream or (not text and not finish):
        message["role"] = "assistant"
    choice = {"index": 0, "finish_reason": finish, key: message}
    return {"id": uid, "object": kind, "created": created, "model": MODEL, "choices": [choice]}


def reasoning_reply(job: Think | Resume, sample: Sample, tok: Tokenizer) -> dict[str, object]:
    stopped = sample.ids[-1] in STOPS
    ids = sample.ids[:-1] if stopped else sample.ids
    raw = tok.decode(list(ids), skip_special_tokens=False)
    choice: dict[str, object] = {"index": 0, "finish_reason": "stop" if stopped else "length"}
    if isinstance(job, Think):
        thought, _, answer = raw.partition("</think>")
        choice["message"] = {"role": "assistant", "reasoning_content": thought, "content": answer}
        kind, prefix = "chat.completion", "chatcmpl-"
    else:
        choice["text"] = raw
        kind, prefix = "text_completion", "cmpl-"
    return {"model": MODEL, "choices": [choice], "usage": usage(job, sample), "created": int(time()),
            "id": prefix + uuid4().hex, "object": kind}


class Service(HTTPServer):
    request_queue_size = 16

    def __init__(self, port: int, cfg: Configuration, tok: Tokenizer, pipes: Pipes) -> None:
        self.tok, self.cfg, self.pipes = tok, cfg, pipes
        super().__init__(("127.0.0.1", port), Handler)


class Handler(BaseHTTPRequestHandler):
    server: Service

    def setup(self) -> None:
        self.request.settimeout(15)
        super().setup()

    def log_message(self, fmt: str, *args: object) -> None:
        pass  # Never log a user-supplied URL or body.

    def headers_for(self, status: int, mime: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()

    def respond(self, status: int, data: object) -> None:
        self.headers_for(status, "application/json")
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode())

    def local(self) -> bool:
        port = self.server.server_port
        allowed = (f"127.0.0.1:{port}", f"localhost:{port}")
        return self.headers.get("Host") in allowed and "Origin" not in self.headers

    def do_GET(self) -> None:
        if not self.local() or self.path != "/v1/models":
            self.send_error(404)
            return
        model = {"id": MODEL, "object": "model", "created": 0, "owned_by": "local"}
        self.respond(200, {"object": "list", "data": [model]})

    def read_chat(self) -> Inference:
        if self.headers.get_content_type() != "application/json" or "Transfer-Encoding" in self.headers:
            raise ValueError("Expected JSON with Content-Length")
        count = int(self.headers.get("Content-Length", "0"))
        if not 0 < count <= 1048576:
            raise ValueError("Invalid request length")
        data = json.loads(self.rfile.read(count))
        cfg = self.server.cfg
        if self.path == "/v1/completions":
            return resume(data, self.server.tok, cfg.window)
        return parse_request(data, self.server.tok, cfg.window, cfg.reasoning, cfg.sampling is not None)

    def do_POST(self) -> None:
        raw = self.path == "/v1/completions" and self.server.cfg.reasoning
        if not self.local() or not (raw or self.path == "/v1/chat/completions"):
            self.send_error(404)
            return
        try:
            chat = self.read_chat()
        except (ValueError, UnicodeError, RecursionError) as exc:
            self.respond(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
            return
        try:
            self.dispatch(chat)
        except (ConnectionError, TimeoutError):
            self.close_connection = True

    def dispatch(self, job: Inference) -> None:
        model = self.server
        match job:
            case Chat():
                self.infer(job)
            case Think() | Resume():
                temp, seed = (job.temperature, job.seed) if isinstance(job, Think) else (0.0, None)
                sample = generate(model.pipes, "hybrid", list(job.ids), job.limit, model.cfg.window,
                                  temperature=temp, seed=seed)
                self.respond(200, reasoning_reply(job, sample, model.tok))
            case _:
                assert_never(job)

    def sse(self, event: dict[str, object] | None) -> None:
        data = json.dumps(event, ensure_ascii=False).encode() if event else b"[DONE]"
        self.wfile.write(b"data: "+data+b"\n\n")
        self.wfile.flush()

    def infer(self, chat: Chat) -> None:
        from tokenizers.decoders import DecodeStream

        model = self.server
        stream = DecodeStream(skip_special_tokens=True)
        uid, created = "chatcmpl-"+uuid4().hex, int(time())

        def send(chunk: tuple[int, ...]) -> None:
            text = "".join(stream.step(model.tok, i) or "" for i in chunk)
            if text:
                self.sse(packet(chat, uid, created, text, None))

        if chat.stream:
            self.headers_for(200, "text/event-stream")
            self.sse(packet(chat, uid, created, "", None))
        sample = generate(model.pipes, "hybrid", list(chat.ids), chat.limit, model.cfg.window,
                          send if chat.stream else None, temperature=chat.temperature, seed=chat.seed)
        reason = "stop" if sample.ids[-1] in STOPS else "length"
        content = "" if chat.stream else model.tok.decode(list(sample.ids))
        final = packet(chat, uid, created, content, reason)
        if not chat.stream:
            self.respond(200, {**final, "usage": usage(chat, sample)})
            return
        self.sse(final)
        if chat.include_usage:
            self.sse({**final, "choices": [], "usage": usage(chat, sample)})
        self.sse(None)


def serve(cfg: Configuration, port: int) -> None:
    from tokenizers import Tokenizer

    if not 1 <= port <= 65535:
        raise ValueError("Choose a local port from 1 through 65535")
    tok = Tokenizer.from_file(str(cfg.models / "tokenizer-compat/tokenizer.json"))
    with resident(cfg.command()) as pipes:
        counters(pipes, cfg)
        with Service(port, cfg, tok, pipes) as service:
            print(f"ish listening on http://127.0.0.1:{port}/v1", file=sys.stderr, flush=True)
            try:
                service.serve_forever()
            except KeyboardInterrupt:
                print("Shutting down ish", file=sys.stderr)
