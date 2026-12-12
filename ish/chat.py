"""Plain chat messages and the two local reasoning requests."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from .engine import sampling_seed
from .rolling import validate

if TYPE_CHECKING:
    from tokenizers import Tokenizer

MODEL = "ish"
OPTIONS = {"model", "messages", "max_tokens", "max_completion_tokens", "temperature", "seed", "n", "stream", "stream_options"}


@dataclass(frozen=True, slots=True)
class Chat:
    ids: tuple[int, ...]
    limit: int
    stream: bool
    include_usage: bool
    temperature: float = 0
    seed: int | None = None
    kind: Literal["chat"] = "chat"


@dataclass(frozen=True, slots=True)
class Think:
    ids: tuple[int, ...]
    limit: int
    temperature: float
    seed: int | None = None
    kind: Literal["think"] = "think"


@dataclass(frozen=True, slots=True)
class Resume:
    ids: tuple[int, ...]
    limit: int
    kind: Literal["resume"] = "resume"


Inference = Chat | Think | Resume


def format_message(raw: object) -> str:
    if not isinstance(raw, dict) or raw.keys() != {"role", "content"}:
        raise ValueError("Expected role and content")
    role, text = raw["role"], raw["content"]
    if role not in ("system", "user", "assistant") or not isinstance(text, str):
        raise ValueError("Expected plain text messages")
    if not text.strip() or any(tag in text for tag in ("<|", "<think>", "</think>")):
        raise ValueError("Empty message or control token")
    return f"<|im_start|>{role}\n{text}<|im_end|>\n"


def encode_chat(tok: Tokenizer, messages: object, thinking: bool = False) -> tuple[int, ...]:
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected a list of messages")
    prompt = "".join(map(format_message, messages))
    if messages[-1]["role"] != "user":
        raise ValueError("End the conversation with a user message")
    effort = "high" if thinking else "off"
    prefix = f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"
    end = "<|im_start|>assistant\n<think>" + ("" if thinking else "</think>")
    return tuple(tok.encode(prefix + prompt + end, add_special_tokens=False).ids)


def stream_usage(opts: object) -> object:
    if not isinstance(opts, dict) or opts.keys() - {"include_usage"}:
        raise ValueError("Unknown stream options")
    return opts.get("include_usage", False)


def parameters(data: object) -> float:
    if not isinstance(data, dict) or data.get("model") != MODEL:
        raise ValueError("Use model ish")
    t, n = data.get("temperature", 0), data.get("n", 1)
    if type(n) is not int or n != 1:
        raise ValueError("Use n=1")
    if type(t) not in (int, float) or not 0 <= t <= 2:
        raise ValueError("Use a temperature between 0 and 2")
    return float(t)


def parse_request(data: object, tok: Tokenizer, window: int, thinking: bool = False,
                  sampling: bool = False) -> Chat | Think:
    if not isinstance(data, dict):
        raise ValueError("JSON object required")
    if data.keys() - OPTIONS:
        raise ValueError("Unsupported request fields")
    temp = parameters(data)
    if {"max_tokens", "max_completion_tokens"} <= data.keys():
        raise ValueError("Specify one output limit")
    count = data.get("max_tokens", data.get("max_completion_tokens", 2048))
    stream = data.get("stream", False)
    usage = stream_usage(data.get("stream_options", {}))
    if (type(count), type(stream), type(usage)) != (int, bool, bool):
        raise ValueError("Invalid token count or streaming flags")
    ids = encode_chat(tok, data.get("messages"), thinking)
    validate(list(ids), count, window)
    return select(ids, count, stream, usage, thinking, temp, sampling, data.get("seed"))


def select(ids: tuple[int, ...], count: int, stream: bool, usage: bool, thinking: bool, temp: float,
           sampling: bool = False, seed: int | None = None) -> Chat | Think:
    if seed is not None:
        if not temp:
            raise ValueError("A seed requires a positive temperature")
        sampling_seed(seed)
    if thinking:
        if stream or usage:
            raise ValueError("Streaming is disabled in reasoning mode")
        return Think(ids, count, temp, seed)
    if temp and not sampling:
        raise ValueError("This server is greedy. Start with --allow-sampling or --reasoning to sample.")
    return Chat(ids, count, stream, usage, temp, seed)


def resume(data: object, tok: Tokenizer, window: int) -> Resume:
    if not isinstance(data, dict) or parameters(data):
        raise ValueError("Expected greedy continuation")
    if data.keys() - {"model", "prompt", "temperature", "max_tokens", "stop", "skip_special_tokens"}:
        raise ValueError("Unsupported continuation fields")
    if data.get("skip_special_tokens", False) is not False or data.get("stop") != ["<|im_end|>"]:
        raise ValueError("Expected the Qwen4 continuation format")
    text, limit = data.get("prompt"), data.get("max_tokens")
    if not all((type(limit) is int, isinstance(text, str), text)):
        raise ValueError("Expected a prompt and an integer limit")
    ids = tok.encode(text, add_special_tokens=False).ids
    validate(ids, limit, window)
    return Resume(tuple(ids), limit)
