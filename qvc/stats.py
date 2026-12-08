# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Paired statistics over seeds. Every seed is one train/test split shared by all models, so the comparison of
two models is paired: per seed, the difference of their test scores."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import stats as st

LEVEL = 0.95


def paired(a: npt.ArrayLike, b: npt.ArrayLike) -> dict[str, Any]:
    """a minus b, per seed. Mean, a t-interval at LEVEL, wins/ties/losses for a, and the exact two-sided sign test
    on the seeds that are not tied."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(d)
    mean = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    half = float(st.t.ppf(0.5 + LEVEL / 2, n - 1) * sd / np.sqrt(n)) if n > 1 else float("nan")
    wins, losses = int((d > 1e-12).sum()), int((d < -1e-12).sum())
    ties = n - wins - losses
    p_sign = float(st.binomtest(wins, wins + losses, 0.5).pvalue) if wins + losses else 1.0
    return {
        "n": n,
        "mean": mean,
        "low": mean - half,
        "high": mean + half,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "p_sign": p_sign,
    }


def mean_interval(a: npt.ArrayLike) -> dict[str, Any]:
    arr = np.asarray(a, dtype=float)
    n = len(arr)
    mean = float(arr.mean())
    half = float(st.t.ppf(0.5 + LEVEL / 2, n - 1) * arr.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return {"n": n, "mean": mean, "low": mean - half, "high": mean + half}


def verdict(p: dict[str, Any]) -> str:
    """'higher' or 'lower' when the interval excludes 0, else 'cannot tell'."""
    if p["low"] > 0:
        return "higher"
    if p["high"] < 0:
        return "lower"
    return "cannot tell"
