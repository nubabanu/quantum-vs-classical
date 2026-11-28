"""Kernel SVMs. The quantum-kernel SVM and the RBF SVM run through the same function: the same SVC on a
precomputed Gram matrix, the same grid of C values, the same number of bandwidth values, the same 3-fold
cross-validation. Only the Gram matrix differs. Logistic regression is tuned on the same folds."""

from __future__ import annotations

import time
import warnings

import numpy as onp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC

from qvc import circuits


def folds(seed: int) -> StratifiedKFold:
    return StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)


def quantum_grams(x_train, x_test, bandwidth: float, repeats: int):
    s_tr = circuits.iqp_states(x_train, bandwidth, repeats)
    s_te = circuits.iqp_states(x_test, bandwidth, repeats)
    return circuits.fidelity_kernel(s_tr, s_tr), circuits.fidelity_kernel(s_te, s_tr)


def rbf_grams(x_train, x_test, gamma: float):
    return rbf_kernel(x_train, x_train, gamma=gamma), rbf_kernel(x_test, x_train, gamma=gamma)


def tune_svm(grams: dict, y_train, cs: list[float], seed: int):
    """grams maps a bandwidth to (K_train, K_test). Returns the chosen bandwidth and C, picked by 3-fold
    cross-validated accuracy (ties: the first in grid order), refitted on the whole training part."""
    best = None
    for bw, (k_tr, _) in grams.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gs = GridSearchCV(SVC(kernel="precomputed"), {"C": cs}, cv=folds(seed), scoring="accuracy").fit(
                k_tr, y_train
            )
        if best is None or gs.best_score_ > best[2]:
            best = (bw, gs.best_params_["C"], float(gs.best_score_))
    return best


def fit_svm(k_tr, k_te, y_train, c: float, seed: int):
    """SVC on a precomputed kernel. Labels from the decision function, probabilities from Platt scaling."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        svc = SVC(kernel="precomputed", C=c, probability=True, random_state=seed).fit(k_tr, y_train)
        pred = svc.predict(k_te)
        prob = svc.predict_proba(k_te)[:, 1]
    return pred, prob


def run_kernel_model(kind: str, x_train, y_train, x_test, cfg: dict, seed: int):
    t0 = time.perf_counter()
    if kind == "qk_svm":
        grams = {bw: quantum_grams(x_train, x_test, bw, cfg["iqp_repeats"]) for bw in cfg["qk_bandwidths"]}
    elif kind == "rbf_svm":
        d = x_train.shape[1]
        grams = {g: rbf_grams(x_train, x_test, g / d) for g in cfg["rbf_gammas_times_d"]}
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


def run_logreg(x_train, y_train, x_test, cfg: dict, seed: int):
    t0 = time.perf_counter()
    gs = GridSearchCV(
        LogisticRegression(max_iter=5000), {"C": cfg["logreg_cs"]}, cv=folds(seed), scoring="accuracy"
    ).fit(x_train, y_train)
    return {
        "pred": gs.predict(x_test),
        "prob": gs.predict_proba(x_test)[:, 1],
        "C": gs.best_params_["C"],
        "seconds": time.perf_counter() - t0,
    }


def shot_gram_train(k: onp.ndarray, shots: int, rng: onp.random.Generator) -> onp.ndarray:
    """Every off-diagonal entry estimated from `shots` runs of the compute-uncompute circuit: the count of 0...0
    outcomes is Binomial(shots, k_ij). The diagonal is 1 by construction and is not measured."""
    n = k.shape[0]
    iu = onp.triu_indices(n, 1)
    est = onp.eye(n)
    est[iu] = rng.binomial(shots, onp.clip(k[iu], 0, 1)) / shots
    est[(iu[1], iu[0])] = est[iu]
    return est


def shot_gram_test(k: onp.ndarray, shots: int, rng: onp.random.Generator) -> onp.ndarray:
    return rng.binomial(shots, onp.clip(k, 0, 1)) / shots


def noisy_grams(x_train, x_test, bandwidth: float, repeats: int, p: float):
    """Train and test Gram matrices from the compute-uncompute circuit with depolarizing noise after every gate.
    Every entry, the diagonal too, is the probability of reading 0...0 on the noisy circuit. Noise makes the circuit
    for (x, x') differ from the one for (x', x); as a QPU run would, each training pair is measured once (x_i
    first, i <= j) and mirrored."""
    full = circuits.noisy_kernel(x_train, x_train, bandwidth, repeats, p)
    upper = onp.triu(full)
    k_tr = upper + onp.triu(full, 1).T
    k_te = circuits.noisy_kernel(x_test, x_train, bandwidth, repeats, p)
    return k_tr, k_te
