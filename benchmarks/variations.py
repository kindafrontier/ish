"""Extra tasks defined after freezing the decoder. The engine only sees the instruction."""
from __future__ import annotations

from dataclasses import dataclass
from random import Random


@dataclass(frozen=True, slots=True)
class Variant:
    prompt: str
    expected: str
    lines: int


def jobs(rng: Random, index: int) -> dict[str, Variant]:
    n = rng.randrange(54, 112)
    start = rng.randrange(51, 732)
    step = rng.randrange(2, 10)
    total = rng.randrange(1600, 3100)
    prefix = "".join(rng.choices("BCDFGHJKLMNPQRSTVWXYZ", k=3))
    names = rng.sample(["sky", "red", "blue", "black", "gold", "white", "rose"], 3+index)
    ids = range(start, start+n)
    end = start+n-1
    plain = " Output only the file contents, with no explanation, code fences or blank lines."
    return {
        f"dispatch-{index}": Variant(
            f"Make a CSV dispatch roster. The first line must be job,team. Use each job number from "
            f"{start} through {end} in ascending order. Cycle through the following teams in the given "
            f"order, starting with the first and restarting as necessary. Teams are {', '.join(names)}."
            " Use no quotes or spaces." + plain,
            "job,team\n" + "\n".join(f"{j},{names[k%len(names)]}" for k,j in enumerate(ids)), n+1),
        f"ports-{index}": Variant(
            f"Write {n} TypeScript exports in ascending order. For each integer i from {start} through "
            f"{end} inclusive, write one line in exactly this format, replacing i and p with decimal "
            f"numbers. Format is export const {prefix}_i = p; where p starts at {total} and increases "
            f"by {step} per line. Use the literal values, one space on each side of =." + plain,
            "\n".join(f"export const {prefix}_{j} = {total+step*k};" for k,j in enumerate(ids)), n),
        f"meters-{index}": Variant(
            f"Write {n} rows of tab-separated readings with no header. The first column is a sample "
            f"number starting at {start}, incrementing by one. The second is an integer starting at "
            f"{total} and decreasing by {step} on each successive line. Use a single literal tab between "
            "the two values." + plain,
            "\n".join(f"{j}\t{total-step*k}" for k,j in enumerate(ids)), n),
        f"frames-{index}": Variant(
            f"Return a manifest listing filenames, one per line, from {prefix}_{start:05d}.webp through "
            f"{prefix}_{end:05d}.webp inclusive. Keep the 5-digit zero padding and increment by 1." + plain,
            "\n".join(f"{prefix}_{j:05d}.webp" for j in ids), n),
    }


def variations(seed: int) -> dict[str, Variant]:
    rng = Random(seed)
    return {key: item for index in range(3) for key, item in jobs(rng, index).items()}


# First 64 bits of SHA-256(roll.patch) at freeze. Keep the suite stable for later changes.
VARIATIONS = variations(0xF6A3F83650163519)
