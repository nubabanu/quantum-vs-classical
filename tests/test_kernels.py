# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Kernel SVM path, shot noise and the noisy kernel circuit."""

from typing import Any

import numpy as np
import pytest
from sklearn.svm import SVC

from qvc import circuits, kernels


def test_precomputed_rbf_path_equals_scikit_learn_rbf_svm() -> None:
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, (80, 3))
    y = (np.sin(4 * x[:, 0]) > x[:, 1]).astype(int)
    xt = rng.uniform(0, 1, (30, 3))
    k_tr, k_te = kernels.rbf_grams(x, xt, 2.0)
    pred, _ = kernels.fit_svm(k_tr, k_te, y, 10.0, seed=0)
    ref = SVC(kernel="rbf", gamma=2.0, C=10.0).fit(x, y).predict(xt)
    np.testing.assert_array_equal(pred, ref)


def test_both_svms_get_the_same_search_budget() -> None:
    import json
    from pathlib import Path

    cfg = json.loads((Path(__file__).resolve().parents[1] / "configs" / "full.json").read_text())
    assert len(cfg["qk_bandwidths"]) == len(cfg["rbf_gammas_times_d"])


@pytest.mark.parametrize("shots", [10, 1000])
def test_shot_estimate_of_the_kernel_is_unbiased_with_binomial_spread(shots: int) -> None:
    rng = np.random.default_rng(1)
    k = np.array([[1.0, 0.3, 0.02], [0.3, 1.0, 0.7], [0.02, 0.7, 1.0]])
    draws = np.array([kernels.shot_gram_train(k, shots, rng) for _ in range(4000)])
    assert np.all(draws == draws.transpose(0, 2, 1))
    np.testing.assert_array_equal(draws[:, range(3), range(3)], 1.0)
    se = np.sqrt(k * (1 - k) / shots / len(draws))
    assert np.all(np.abs(draws.mean(0) - k) <= 5 * se + 1e-12)
    var = draws.var(0)[np.triu_indices(3, 1)]
    expected = (k * (1 - k) / shots)[np.triu_indices(3, 1)]
    np.testing.assert_allclose(var, expected, rtol=0.15)


def test_binomial_shot_model_matches_pennylane_sampling() -> None:
    """The fraction of 0...0 reads that PennyLane's sampler returns for the kernel circuit agrees with the exact
    probability within the binomial error, which is the model the shot study uses."""
    import pennylane as qml

    rng = np.random.default_rng(2)
    xa, xb = rng.uniform(0, 1, 3), rng.uniform(0, 1, 3)
    exact = float(circuits.kernel_entries(xa[None], xb[None], 0.5, 2)[0])
    shots = 20000
    dev_fn: Any = qml.device
    qnode_fn: Any = qml.qnode
    set_shots_fn: Any = qml.set_shots
    dev = dev_fn("default.qubit", wires=3, seed=7)

    def _c() -> Any:
        circuits.iqp_ops(xa, 3, 0.5, 2)
        circuits.iqp_inverse_ops(xb, 3, 0.5, 2)
        return qml.probs(wires=range(3))

    c = set_shots_fn(shots)(qnode_fn(dev)(_c))
    est = float(np.asarray(c())[0])
    assert abs(est - exact) <= 4 * np.sqrt(exact * (1 - exact) / shots)


def test_noisy_grams_without_noise_equal_the_exact_grams() -> None:
    rng = np.random.default_rng(3)
    x, xt = rng.uniform(0, 1, (7, 3)), rng.uniform(0, 1, (4, 3))
    k_tr, k_te = kernels.quantum_grams(x, xt, 0.5, 2)
    n_tr, n_te = kernels.noisy_grams(x, xt, 0.5, 2, 0.0)
    np.testing.assert_allclose(n_tr, k_tr, atol=1e-12)
    np.testing.assert_allclose(n_te, k_te, atol=1e-12)


def test_noisy_grams_are_symmetric_with_a_diagonal_below_one() -> None:
    rng = np.random.default_rng(4)
    x, xt = rng.uniform(0, 1, (6, 3)), rng.uniform(0, 1, (2, 3))
    n_tr, n_te = kernels.noisy_grams(x, xt, 0.5, 2, 0.01)
    np.testing.assert_allclose(n_tr, n_tr.T, atol=1e-12)
    assert np.all(np.diag(n_tr) < 1) and np.all(np.diag(n_tr) > 0.5)
    assert n_te.shape == (2, 6)
