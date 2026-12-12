"""Generate the edit suite from frozen v0.1.0 source, preserving whitespace."""
import json
import sys
from pathlib import Path


def prompts(holdout: bool) -> dict[str, str]:
    source = Path(__file__).with_name("sources") / "engine.py.in"
    tasks = {
        "rename": "Rename the function generate to decode and change nothing else.",
        "timeout": "Increase the subprocess shutdown timeout from five to ten seconds. Make no other changes.",
        "docs": "Add a one-line docstring to each function. Preserve everything else.",
        "stops": "Rename STOPS to EOS_IDS everywhere. Make no other changes.",
        "precision": "Change both timing measurements from milliseconds to seconds. Update their field names to first_s and elapsed_s. Leave everything else unchanged.",
        "error": "Change the error text Unexpected engine response to Invalid engine reply. Preserve all other text.",
        "imports": "Add a single import of sys immediately after import subprocess. Do not touch other lines.",
    }
    if holdout:
        source = source.with_name("bench.py.in")
        tasks = {
            "class": "Rename the class Pair to Comparison and update all references. Change nothing else.",
            "tail": "Report the 90th percentile in place of the 95th percentile. Rename the field accordingly.",
            "message": "Replace the error message Expected nonempty binary score strings with Invalid score data. Preserve everything else.",
            "fraction": "Add an import of Fraction from fractions immediately before the import from math. No other changes.",
        }
    return {name: f"{task} Return the entire updated file in a Python code block.\n\n"
                  f"{chr(96)*3}python\n{source.read_text()}{chr(96)*3}" for name, task in tasks.items()}


if __name__ == "__main__":
    print(json.dumps(prompts("--holdout" in sys.argv)))
