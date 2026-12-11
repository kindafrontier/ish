"""Generate the edit suite from the checked-out source, preserving whitespace."""
import json
import sys
from pathlib import Path

source = Path(__file__).resolve().parents[1] / "ish" / "engine.py"
tasks = {
    "rename": "Rename the function generate to decode and change nothing else.",
    "timeout": "Increase the subprocess shutdown timeout from five to ten seconds. Make no other changes.",
    "docs": "Add a one-line docstring to each function. Preserve everything else.",
    "stops": "Rename STOPS to EOS_IDS everywhere. Make no other changes.",
    "precision": "Change both timing measurements from milliseconds to seconds. Update their field names to first_s and elapsed_s. Leave everything else unchanged.",
    "error": "Change the error text Unexpected engine response to Invalid engine reply. Preserve all other text.",
    "imports": "Add a single import of sys immediately after import subprocess. Do not touch other lines.",
}
if "--holdout" in sys.argv:
    source = source.with_name("bench.py")
    tasks = {
        "class": "Rename the class Pair to Comparison and update all references. Change nothing else.",
        "tail": "Report the 90th percentile in place of the 95th percentile. Rename the field accordingly.",
        "message": "Replace the error message Expected nonempty binary score strings with Invalid score data. Preserve everything else.",
        "fraction": "Add an import of Fraction from fractions immediately before the import from math. No other changes.",
    }
print(json.dumps({name: f"{task} Return the entire updated file in a Python code block.\n\n"
                        f"```python\n{source.read_text()}```" for name, task in tasks.items()}))
