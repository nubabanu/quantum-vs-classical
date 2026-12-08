# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Splits, scaling without leakage, and the paired statistics."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as st

from qvc import data, stats

CFG = json.loads((Path(__file__).resolve().parents[1] / "configs" / "full.json").read_text())


@pytest.mark.parametrize("name", ["moons", "iris", "breast_cancer_4", "breast_cancer_10"])
def test_features_are_scaled_with_training_statistics_only(name: str) -> None:
    sp = data.split(name, CFG, seed=0)
    assert sp.x_train.min() == pytest.approx(0) and sp.x_train.max() == pytest.approx(1)
    np.testing.assert_allclose(sp.x_train.min(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(sp.x_train.max(axis=0), 1, atol=1e-12)
    assert sp.x_train.shape[1] == (data.pca_components(name) or sp.x_train.shape[1])


def test_split_depends_on_the_seed_and_is_stratified() -> None:
    a, b = data.split("iris", CFG, 0), data.split("iris", CFG, 1)
    assert not np.array_equal(a.y_test, b.y_test) or not np.allclose(a.x_test, b.x_test)
    assert abs(a.y_train.mean() - 0.5) < 0.02 and abs(a.y_test.mean() - 0.5) < 0.02
    c = data.split("iris", CFG, 0)
    np.testing.assert_array_equal(a.x_test, c.x_test)


def test_dataset_sizes() -> None:
    sizes = {name: len(data.raw_dataset(name, CFG)[1]) for name in ("moons", "iris", "breast_cancer", "circuit_labels")}
    assert sizes == {"moons": 200, "iris": 100, "breast_cancer": 569, "circuit_labels": 200}


def test_paired_interval_and_sign_test() -> None:
    a = np.array([0.9, 0.8, 0.85, 0.7, 0.95, 0.9])
    b = np.array([0.8, 0.8, 0.75, 0.75, 0.9, 0.8])
    p = stats.paired(a, b)
    d = a - b
    half = st.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    assert p["mean"] == pytest.approx(d.mean())
    assert p["low"] == pytest.approx(d.mean() - half)
    assert p["high"] == pytest.approx(d.mean() + half)
    assert (p["wins"], p["ties"], p["losses"]) == (4, 1, 1)
    assert p["p_sign"] == pytest.approx(st.binomtest(4, 5, 0.5).pvalue)


def test_verdict_needs_the_whole_interval_on_one_side() -> None:
    assert stats.verdict({"low": 0.01, "high": 0.2}) == "higher"
    assert stats.verdict({"low": -0.2, "high": -0.01}) == "lower"
    assert stats.verdict({"low": -0.01, "high": 0.2}) == "cannot tell"
