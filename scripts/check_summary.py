# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Recompute results/summary.json from results/runs.json and fail if it differs from the committed file.

python scripts/check_summary.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qvc.summary import summarise  # noqa: E402


def main() -> None:
    res = ROOT / "results"
    runs = json.loads((res / "runs.json").read_text(encoding="utf-8"))
    env = json.loads((res / "environment.json").read_text(encoding="utf-8"))
    fresh = json.loads(json.dumps(summarise(runs, env)))
    committed = json.loads((res / "summary.json").read_text(encoding="utf-8"))
    if fresh != committed:
        print("results/summary.json differs from the summary of results/runs.json; run python -m qvc.summary")
        sys.exit(1)
    print("summary.json matches runs.json")


if __name__ == "__main__":
    main()
