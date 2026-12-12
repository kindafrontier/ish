"""Look up one rendering job, then generate the complete list of image filenames."""
from __future__ import annotations

from dataclasses import dataclass
from random import Random
from typing import Callable

DEPTHS = (5, 50, 95)


@dataclass(frozen=True, slots=True)
class Job:
    number: int
    stem: str
    start: int
    end: int

    def record(self) -> str:
        return f"{self.number},{self.stem},{self.start},{self.end}\n"

    def files(self) -> str:
        return "\n".join(f"{self.stem}_{n}.webp" for n in range(self.start, self.end + 1))


def jobs(depth: int, count: int) -> list[Job]:
    """Keep the target fixed at a given depth while making the catalog longer."""
    rng = Random(0xF6A3F836 + depth)
    records = []
    numbers = Random(0x50163519 + depth).sample(range(1_000_000, 10_000_000), count)
    for i, number in enumerate(numbers):
        stem = "".join(rng.choices("BCDFGHJKLMNPQRSTVWXYZ", k=5))
        first = rng.randrange(11200, 98000)
        frames = rng.randrange(120, 420) if i else 256
        records.append(Job(number, stem, first, first + frames - 1))
    return records


def request(lines: list[str], query: int) -> str:
    return (
        "The following CSV is the render queue. Each row describes one job.\n"
        "job,stem,first_frame,last_frame\n" + "".join(lines) +
        f"\nFind job {query}. Write its complete file manifest. "
        "Each line must contain the stem, then an underscore, then the decimal frame number, "
        "then the extension .webp. Start at first_frame and end at last_frame, both inclusive. "
        "Keep ascending order. No header, blank lines, ellipses, markdown or explanations."
    )


def encode(size: int, depth: int, tokenize: Callable[[str], tuple[int, ...]]) -> tuple[int, ...]:
    count = max(2, (size-100)//24)
    for _ in range(5):
        target, *others = jobs(depth, count)
        lines = [item.record() for item in others]
        lines.insert(round(len(lines)*depth/100), target.record())
        ids = tokenize(request(lines, target.number))
        if abs(len(ids)-size) <= max(32, size//200):
            return ids
        count = max(2, round(count*size/len(ids)))
    raise ValueError("Could not reach catalog size")


def valid(name: str, text: str) -> bool:
    _, percent, _ = name.split("-")
    return text.strip("\r\n") == jobs(int(percent), 1)[0].files()
