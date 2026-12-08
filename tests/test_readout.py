# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The readout bit-flip equals its classical confusion map, and results/readout_moons.json agrees with itself."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from qvc import circuits, kernels, readout, stats

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results" / "readout_moons.json"


def _block(a: list[float], b: list[float]) -> dict[str, Any]:
    paired = stats.paired(a, b)
    out: dict[str, Any] = {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in paired.items()}
    out["verdict"] = stats.verdict(out)
    return out


def test_readout_bitflip_matches_the_one_qubit_confusion_map() -> None:
    rng = np.random.default_rng(4)
    x = rng.uniform(0, 1, (8, 2))
    w = rng.uniform(0, 2 * np.pi, 12)
    p = readout.READOUT_P
    exact = np.asarray(circuits.vqc_prob(x, w, 2, 3))
    via_channel = np.asarray(circuits.vqc_prob(x, w, 2, 3, 0.0, p))
    np.testing.assert_allclose(via_channel, (1.0 - 2.0 * p) * exact + p, atol=1e-10)
    np.testing.assert_allclose(np.asarray(circuits.vqc_prob(x, w, 2, 3, 0.0, 0.0)), exact, atol=1e-12)
    # p = 1 flips the measured bit, so the class probability is complemented
    np.testing.assert_allclose(np.asarray(circuits.vqc_prob(x, w, 2, 3, 0.0, 1.0)), 1.0 - exact, atol=1e-10)


def test_kernel_readout_map_matches_the_bitflip_channel() -> None:
    rng = np.random.default_rng(5)
    xa, xb = rng.uniform(0, 1, (4, 2)), rng.uniform(0, 1, (4, 2))
    p = readout.READOUT_P
    via_channel = circuits.kernel_entries(xa, xb, 0.5, 2, 0.0, p)
    via_map = circuits.zero_prob_after_readout(circuits.kernel_probs(xa, xb, 0.5, 2), p)
    np.testing.assert_allclose(via_channel, via_map, atol=1e-10)
    np.testing.assert_allclose(
        circuits.kernel_entries(xa, xb, 0.5, 2, 0.0, 0.0), circuits.kernel_entries(xa, xb, 0.5, 2), atol=1e-12
    )


def test_readout_grams_match_the_channel_and_keep_a_symmetric_train_matrix() -> None:
    rng = np.random.default_rng(1)
    x_train = rng.uniform(0, 1, (5, 2))
    x_test = rng.uniform(0, 1, (3, 2))
    p = readout.READOUT_P
    k_train, k_test = kernels.readout_grams(x_train, x_test, 0.5, 2, p)
    assert k_train.shape == (5, 5)
    assert k_test.shape == (3, 5)
    np.testing.assert_allclose(k_train, k_train.T, atol=1e-12)
    # U(x)^dagger U(x) is the identity, so the diagonal is the all-zero probability after the bit flips.
    np.testing.assert_allclose(np.diag(k_train), (1.0 - p) ** 2, atol=1e-8)
    direct = circuits.kernel_entries(x_test, np.repeat(x_train[:1], len(x_test), axis=0), 0.5, 2, 0.0, p)
    np.testing.assert_allclose(k_test[:, 0], direct, atol=1e-8)
    with pytest.raises(ValueError, match="power of two"):
        circuits.zero_prob_after_readout(np.ones(3), p)


def test_readout_moons_result_is_internally_consistent() -> None:
    data = json.loads(RESULT.read_text(encoding="utf-8"))
    assert data["dataset"] == "moons"
    assert data["readout_p"] == readout.READOUT_P
    assert data["gate_noise_p"] == 0.0
    assert data["readout_channel"] == "qml.BitFlip"
    assert data["simulator"] == "analytic"
    assert "speed-up" in data["note"]
    records = data["records"]
    diff = data["paired_accuracy_difference"]
    assert [r["seed"] for r in records] == list(range(diff["n"]))
    assert diff["n"] == len(records)

    best_q: list[float] = []
    best_c: list[float] = []
    vqc: list[float] = []
    mlp: list[float] = []
    qk: list[float] = []
    rbf: list[float] = []
    for rec in records:
        q_acc = rec["readout_accuracy"]
        c_acc = rec["noiseless_accuracy"]
        q = max(float(q_acc["vqc"]), float(q_acc["qk_svm"]))
        c = max(float(c_acc["mlp"]), float(c_acc["rbf_svm"]), float(c_acc["logreg"]))
        assert rec["best_quantum_accuracy"] == pytest.approx(q)
        assert rec["best_classical_accuracy"] == pytest.approx(c)
        assert rec["difference"] == pytest.approx(q - c)
        assert 0.0 <= q <= 1.0 and 0.0 <= c <= 1.0
        assert math.isfinite(rec["readout_log_loss"]["vqc"]) and rec["readout_log_loss"]["vqc"] >= 0.0
        assert math.isfinite(rec["readout_log_loss"]["qk_svm"]) and rec["readout_log_loss"]["qk_svm"] >= 0.0
        best_q.append(q)
        best_c.append(c)
        vqc.append(float(q_acc["vqc"]))
        mlp.append(float(c_acc["mlp"]))
        qk.append(float(q_acc["qk_svm"]))
        rbf.append(float(c_acc["rbf_svm"]))

    assert diff == _block(best_q, best_c)
    assert data["vqc_minus_mlp"] == _block(vqc, mlp)
    assert data["qk_svm_minus_rbf_svm"] == _block(qk, rbf)
    assert diff["mean"] == pytest.approx(round(float(np.mean(np.subtract(best_q, best_c))), 4))

    runs = json.loads((ROOT / "results" / "runs.json").read_text(encoding="utf-8"))
    published = {int(r["seed"]): r["models"] for r in runs["records"] if r["dataset"] == "moons"}
    match = all(
        rec["noiseless_accuracy"][m] == pytest.approx(published[rec["seed"]][m]["accuracy"], abs=1e-12)
        for rec in records
        for m in readout.MODELS
    )
    assert match is True
    assert data["noiseless_accuracies_match_committed_runs"] is True
    rebuilt = readout.assemble(records, readout.committed_moons_accuracy())
    assert rebuilt["paired_accuracy_difference"] == diff
    assert rebuilt["vqc_minus_mlp"] == data["vqc_minus_mlp"]
    assert rebuilt["qk_svm_minus_rbf_svm"] == data["qk_svm_minus_rbf_svm"]
    assert rebuilt["noiseless_accuracies_match_committed_runs"] is True
    assert rebuilt["note"] == data["note"]


def test_readout_cache_keys_by_config_and_avoids_stale_scores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_a: dict[str, Any] = {"seeds": 1, "steps": 40, "moons_noise": 0.25}
    cfg_b: dict[str, Any] = {"seeds": 1, "steps": 80, "moons_noise": 0.25}
    cfg_c: dict[str, Any] = {"seeds": 1, "steps": 40, "moons_noise": 0.35}

    cache_a = readout.cache_dir(cfg_a, readout.READOUT_P, tmp_path)
    cache_a_again = readout.cache_dir({"moons_noise": 0.25, "steps": 40, "seeds": 1}, readout.READOUT_P, tmp_path)
    cache_b = readout.cache_dir(cfg_b, readout.READOUT_P, tmp_path)
    cache_c = readout.cache_dir(cfg_c, readout.READOUT_P, tmp_path)

    assert cache_a == cache_a_again
    assert len({cache_a, cache_b, cache_c}) == 3

    calls: list[tuple[int, int, float]] = []

    def fake_one_seed(seed: int, cfg: dict[str, Any], p_readout: float) -> dict[str, Any]:
        calls.append((seed, int(cfg["steps"]), float(cfg["moons_noise"])))
        score = float(cfg["steps"]) / 100.0 + float(cfg["moons_noise"]) - p_readout
        return {"seed": seed, "best_quantum_accuracy": score}

    monkeypatch.setattr(readout, "one_seed", fake_one_seed)

    first = readout._job((0, cfg_a, readout.READOUT_P, str(cache_a)))
    cached = readout._job((0, cfg_a, readout.READOUT_P, str(cache_a)))
    second = readout._job((0, cfg_b, readout.READOUT_P, str(cache_b)))

    assert cached == first
    assert second != first
    assert second["best_quantum_accuracy"] == pytest.approx(0.8 + 0.25 - readout.READOUT_P)
    assert calls == [(0, 40, 0.25), (0, 80, 0.25)]
