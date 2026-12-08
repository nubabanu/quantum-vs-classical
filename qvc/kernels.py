# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Kernel SVMs. The quantum-kernel SVM and the RBF SVM run through the same function: the same SVC on a
precomputed Gram matrix, the same grid of C values, the same number of bandwidth values, the same 3-fold
cross-validation. Only the Gram matrix differs. Logistic regression is tuned on the same folds."""

from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as onp
import numpy.typing as npt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC

from qvc import circuits

FloatArray = npt.NDArray[onp.float64]
IntArray = npt.NDArray[onp.int_]


def folds(seed: int) -> StratifiedKFold:
    return StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)


def quantum_grams(
    x_train: FloatArray, x_test: FloatArray, bandwidth: float, repeats: int
) -> tuple[FloatArray, FloatArray]:
    s_tr = circuits.iqp_states(x_train, bandwidth, repeats)
    s_te = circuits.iqp_states(x_test, bandwidth, repeats)
    return circuits.fidelity_kernel(s_tr, s_tr), circuits.fidelity_kernel(s_te, s_tr)


def rbf_grams(x_train: FloatArray, x_test: FloatArray, gamma: float) -> tuple[FloatArray, FloatArray]:
    return (
        onp.asarray(rbf_kernel(x_train, x_train, gamma=gamma), dtype=onp.float64),
        onp.asarray(rbf_kernel(x_test, x_train, gamma=gamma), dtype=onp.float64),
    )


def tune_svm(
    grams: dict[float, tuple[FloatArray, FloatArray]], y_train: IntArray, cs: list[float], seed: int
) -> tuple[float, float, float]:
    """grams maps a bandwidth to (K_train, K_test). Returns the chosen bandwidth and C, picked by 3-fold
    cross-validated accuracy (ties: the first in grid order), refitted on the whole training part."""
    best: tuple[float, float, float] | None = None
    for bw, (k_tr, _) in grams.items():
        gs = GridSearchCV(SVC(kernel="precomputed"), {"C": cs}, cv=folds(seed), scoring="accuracy").fit(k_tr, y_train)
        if best is None or gs.best_score_ > best[2]:
            best = (float(bw), float(gs.best_params_["C"]), float(gs.best_score_))
    assert best is not None
    return best


def fit_svm(k_tr: FloatArray, k_te: FloatArray, y_train: IntArray, c: float, seed: int) -> tuple[IntArray, FloatArray]:
    """SVC on a precomputed kernel. Labels from the decision function, probabilities from Platt scaling."""
    # sklearn 1.9 warns that SVC(probability=True) is deprecated. The fit still uses Platt scaling.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=FutureWarning,
            message=r"The `probability` parameter was deprecated",
        )
        svc = SVC(kernel="precomputed", C=c, probability=True, random_state=seed).fit(k_tr, y_train)
        pred = onp.asarray(svc.predict(k_te), dtype=onp.int_)
        prob = onp.asarray(svc.predict_proba(k_te)[:, 1], dtype=onp.float64)
    return pred, prob


def run_kernel_model(
    kind: str, x_train: FloatArray, y_train: IntArray, x_test: FloatArray, cfg: dict[str, Any], seed: int
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if kind == "qk_svm":
        grams = {
            float(bw): quantum_grams(x_train, x_test, float(bw), cfg["iqp_repeats"]) for bw in cfg["qk_bandwidths"]
        }
    elif kind == "rbf_svm":
        d = x_train.shape[1]
        grams = {float(g): rbf_grams(x_train, x_test, float(g) / d) for g in cfg["rbf_gammas_times_d"]}
    else:
        raise ValueError(kind)
    bw, c, cv = tune_svm(grams, y_train, cfg["svm_cs"], seed)
    k_tr, k_te = grams[bw]
    pred, prob = fit_svm(k_tr, k_te, y_train, c, seed)
    return {
        "pred": pred,
        "prob": prob,
        "bandwidth": bw,
        "C": c,
        "cv_accuracy": cv,
        "seconds": time.perf_counter() - t0,
        "grams": grams,
    }


def run_logreg(
    x_train: FloatArray, y_train: IntArray, x_test: FloatArray, cfg: dict[str, Any], seed: int
) -> dict[str, Any]:
    t0 = time.perf_counter()
    gs = GridSearchCV(
        LogisticRegression(max_iter=5000), {"C": cfg["logreg_cs"]}, cv=folds(seed), scoring="accuracy"
    ).fit(x_train, y_train)
    return {
        "pred": onp.asarray(gs.predict(x_test), dtype=onp.int_),
        "prob": onp.asarray(gs.predict_proba(x_test)[:, 1], dtype=onp.float64),
        "C": float(gs.best_params_["C"]),
        "seconds": time.perf_counter() - t0,
    }


def shot_gram_train(k: FloatArray, shots: int, rng: onp.random.Generator) -> FloatArray:
    """Every off-diagonal entry estimated from `shots` runs of the compute-uncompute circuit: the count of 0...0
    outcomes is Binomial(shots, k_ij). The diagonal is 1 by construction and is not measured."""
    n = k.shape[0]
    iu = onp.triu_indices(n, 1)
    est = onp.eye(n, dtype=onp.float64)
    est[iu] = rng.binomial(shots, onp.clip(k[iu], 0, 1)) / shots
    est[(iu[1], iu[0])] = est[iu]
    return est


def shot_gram_test(k: FloatArray, shots: int, rng: onp.random.Generator) -> FloatArray:
    return onp.asarray(rng.binomial(shots, onp.clip(k, 0, 1)) / shots, dtype=onp.float64)


def _paired_readout_zero(
    xa: FloatArray, xb: FloatArray, bandwidth: float, repeats: int, p_readout: float
) -> FloatArray:
    """P(0...0) for already-paired rows (xa[k], xb[k]) after symmetric readout and no gate noise.

    Statevector probabilities, then the bit-flip confusion map. That map equals ``qml.BitFlip`` on every
    qubit before the measurement; the kernel test checks the equality on a small batch. Chunked so a
    moons Gram matrix stays on the analytic statevector simulator.
    """
    out = onp.empty(len(xa), dtype=onp.float64)
    chunk = 2048
    for start in range(0, len(xa), chunk):
        sl = slice(start, start + chunk)
        probs = circuits.kernel_probs(xa[sl], xb[sl], bandwidth, repeats)
        out[sl] = circuits.zero_prob_after_readout(probs, p_readout)
    return out


def readout_grams(
    x_train: FloatArray, x_test: FloatArray, bandwidth: float, repeats: int, p_readout: float
) -> tuple[FloatArray, FloatArray]:
    """Train and test Gram matrices with a symmetric readout bit-flip on every qubit and no gate noise.

    Every entry, the diagonal too, is P(0...0) after that channel. As in ``noisy_grams``, each training
    pair is measured once (lower index first) and mirrored. The test matrix is U(x_test) then
    U(x_train)^dagger, the same order as ``noisy_kernel``.
    """
    n = len(x_train)
    rows, cols = onp.triu_indices(n, 0)
    upper = onp.zeros((n, n), dtype=onp.float64)
    upper[rows, cols] = _paired_readout_zero(x_train[rows], x_train[cols], bandwidth, repeats, p_readout)
    k_tr = onp.asarray(upper + onp.triu(upper, 1).T, dtype=onp.float64)
    ia = onp.repeat(onp.arange(len(x_test)), n)
    ib = onp.tile(onp.arange(n), len(x_test))
    k_te = _paired_readout_zero(x_test[ia], x_train[ib], bandwidth, repeats, p_readout).reshape(len(x_test), n)
    return k_tr, k_te


def noisy_grams(
    x_train: FloatArray, x_test: FloatArray, bandwidth: float, repeats: int, p: float
) -> tuple[FloatArray, FloatArray]:
    """Train and test Gram matrices from the compute-uncompute circuit with depolarizing noise after every gate.
    Every entry, the diagonal too, is the probability of reading 0...0 on the noisy circuit. Noise makes the circuit
    for (x, x') differ from the one for (x', x); as a QPU run would, each training pair is measured once (x_i
    first, i <= j) and mirrored."""
    full = circuits.noisy_kernel(x_train, x_train, bandwidth, repeats, p)
    upper = onp.triu(full)
    k_tr = onp.asarray(upper + onp.triu(full, 1).T, dtype=onp.float64)
    k_te = circuits.noisy_kernel(x_test, x_train, bandwidth, repeats, p)
    return k_tr, k_te
