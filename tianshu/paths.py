"""Immutable calibration inputs and disposable local outputs."""

import json
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
# The wheel carries the reference files beside the modules. A source
# checkout keeps them at the repository root for browsing on GitHub.
INSTALLED = (PACKAGE / "inputs").is_dir()
ROOT = PACKAGE if INSTALLED else PACKAGE.parent
INPUTS = ROOT / "inputs"
RUNS = (Path.cwd() if INSTALLED else ROOT) / "runs"
RESULTS = ROOT / "results"


def load_input(name):
    return json.loads((INPUTS / name).read_text(encoding="utf-8"))
