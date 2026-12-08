# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Recount every number in README.md against the result files and the config, and list any mismatch.

    python scripts/recount.py      # exit 1 on any mismatch (run in CI)

Three checks:
1. The results block, regenerated from results/summary.json by make_tables.py, equals the block in the README.
2. Independently of how the block was written: every number in the block is found among the values of
   results/summary.json, results/readout_moons.json and configs/full.json, directly or after one of the formats
   the tables use (share to percent with one decimal, three or two decimals, whole numbers, thousands separators).
3. Every number in the prose outside the block (code blocks and the reading list excepted) is found the same way,
   or is a version the project pins, or one of the few constants listed in PROSE_CONSTANTS.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import make_tables  # noqa: E402

VERSION = re.compile(r"(?<![\w.])\d+(?:\.\d+){2,}(?![\w])")
NUMBER = re.compile(r"(?<![\w.\-/])-?\d[\d,]*(?:\.\d+)?(?:e[+-]?\d+)?(?![\w])")
# numbers in the prose that are not results: the interval level, class 1, the year of a cited paper
PROSE_CONSTANTS = {"95", "1", "2019"}


def tokens(text: str) -> list[str]:
    text = re.sub(r"(?m)^\s*\d+\. ", "", text)  # list markers
    text = text.replace(chr(0x2212), "-")
    versions = VERSION.findall(text)
    return versions + [m.group(0) for m in NUMBER.finditer(VERSION.sub(" ", text))]


def pinned_versions() -> set[str]:
    out = set()
    for f in ROOT.glob("requirements*.txt"):
        out |= set(re.findall(r"==(\d+(?:\.\d+)+)", f.read_text(encoding="utf-8")))
    return out


def leaves(obj: Any, out: list[float | str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and re.fullmatch(r"\d+(?:\.\d+)?", k):
                out.append(float(k))
            elif isinstance(k, str):
                out.extend(float(t) for t in re.findall(r"(?<![a-z])\d+(?:\.\d+)?", k))
            leaves(v, out)
    elif isinstance(obj, list):
        for v in obj:
            leaves(v, out)
    elif isinstance(obj, bool) or obj is None:
        return
    elif isinstance(obj, int | float):
        out.append(float(obj))
    elif isinstance(obj, str):
        for t in re.findall(r"\d+(?:\.\d+)+", obj):
            out.append(t)


def formats(v: float) -> set[str]:
    out: set[str] = set()
    for x in (v, -v, abs(v)):
        out |= {f"{x:.0f}", f"{x:.1f}", f"{x:.2f}", f"{x:.3f}", f"{x:,.0f}", f"{100 * x:.1f}", f"{100 * x:.0f}"}
        out.add(make_tables.g(x))
        if float(x).is_integer():
            out.add(str(int(x)))
            out.add(f"{int(x):,}")
    return {s.replace(",", "") for s in out} | out


def allowed() -> set[str]:
    values: list[float | str] = []
    leaves(json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8")), values)
    leaves(json.loads((ROOT / "results" / "readout_moons.json").read_text(encoding="utf-8")), values)
    leaves(json.loads((ROOT / "configs" / "full.json").read_text(encoding="utf-8")), values)
    out: set[str] = pinned_versions()
    for v in values:
        if isinstance(v, str):
            out.add(v)
        else:
            out |= formats(v)
    return out


def main() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    head, rest = readme.split(make_tables.BEGIN, 1)
    block, tail = rest.split(make_tables.END, 1)
    problems: list[str] = []

    fresh = make_tables.block(ROOT / "results").splitlines()
    current = block.strip("\n").splitlines()
    for i, (a, b) in enumerate(zip(current, fresh, strict=False)):
        if a != b:
            problems.append(f"block line {i + 1} differs from the regenerated one:\n  README: {a}\n  fresh:  {b}")
    if len(current) != len(fresh):
        problems.append(f"block has {len(current)} lines, the regenerated one {len(fresh)}")

    ok = allowed()
    block_tokens = tokens(block)
    for tok in block_tokens:
        if tok not in ok and tok.replace(",", "") not in ok:
            problems.append(f"number in the results block not found in results/ or the config: {tok}")

    prose = head + tail.split("## Reading")[0]  # the reading list has volume numbers and years
    prose = re.sub(r"```.*?```", "", prose, flags=re.S)
    prose = re.sub(r"`[^`]*`", "", prose)
    prose = re.sub(r"\]\([^)]*\)", "]", prose)  # link targets
    prose_tokens = tokens(prose)
    for tok in prose_tokens:
        if tok not in ok and tok.replace(",", "") not in ok and tok not in PROSE_CONSTANTS:
            problems.append(f"number in the prose not found in results/ or the config: {tok}")

    print(f"checked {len(block_tokens)} numbers in the results block and {len(prose_tokens)} in the prose")
    if problems:
        print(f"{len(problems)} mismatch(es):")
        for p in problems:
            print(" -", p)
        sys.exit(1)
    print("no mismatches")


if __name__ == "__main__":
    main()
