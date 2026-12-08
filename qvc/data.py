# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Datasets and splits. Every model sees the same features: each column scaled to [0, 1] with the minimum and
maximum of the training part only (after PCA, also fitted on the training part only, where a dataset uses it)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.datasets import load_breast_cancer, load_iris, make_moons
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class Split:
    x_train: npt.NDArray[np.float64]
    y_train: npt.NDArray[np.int_]
    x_test: npt.NDArray[np.float64]
    y_test: npt.NDArray[np.int_]


def raw_dataset(name: str, cfg: dict[str, Any]) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int_]]:
    """Features and 0/1 labels before any scaling. The dataset itself is fixed; only the split changes per seed."""
    if name == "moons":
        x, y = make_moons(n_samples=cfg["moons_samples"], noise=cfg["moons_noise"], random_state=cfg["data_seed"])
    elif name == "iris":
        # versicolor (1) against virginica (2): the two iris classes that overlap
        d: Any = load_iris()
        keep = d.target > 0
        x, y = d.data[keep], (d.target[keep] == 2).astype(int)
    elif name.startswith("breast_cancer"):
        d = load_breast_cancer()
        x, y = d.data, d.target.astype(int)
    elif name == "circuit_labels":
        from qvc.circuits import teacher_z

        # uniform inputs; labels from a random circuit of the VQC's own shape; points with |<Z_0>| below the
        # margin are dropped so the two classes are separated by a gap, as in Havlicek et al. 2019
        rng = np.random.default_rng(cfg["data_seed"])
        x = rng.uniform(0.0, 1.0, size=(20 * cfg["circuit_samples"], cfg["circuit_qubits"]))
        z = teacher_z(x, layers=cfg["layers"], seed=cfg["data_seed"])
        keep = np.flatnonzero(np.abs(z) >= cfg["circuit_margin"])[: cfg["circuit_samples"]]
        if len(keep) < cfg["circuit_samples"]:
            raise ValueError("margin too large for the requested number of samples")
        x, y = x[keep], (z[keep] < 0).astype(int)
    else:
        raise ValueError(name)
    return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.int_)


def pca_components(name: str) -> int | None:
    """breast_cancer_4 means the breast cancer data reduced to 4 principal components (4 qubits)."""
    if name.startswith("breast_cancer_"):
        return int(name.rsplit("_", 1)[1])
    return None


def split(name: str, cfg: dict[str, Any], seed: int) -> Split:
    x, y = raw_dataset(name, cfg)
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=cfg["test_size"], stratify=y, random_state=seed)
    x_tr_arr = np.asarray(x_tr, dtype=np.float64)
    x_te_arr = np.asarray(x_te, dtype=np.float64)
    y_tr_arr = np.asarray(y_tr, dtype=np.int_)
    y_te_arr = np.asarray(y_te, dtype=np.int_)
    k = pca_components(name)
    if k is not None:
        std = StandardScaler().fit(x_tr_arr)
        pca = PCA(n_components=k, random_state=0).fit(std.transform(x_tr_arr))
        x_tr_arr = np.asarray(pca.transform(std.transform(x_tr_arr)), dtype=np.float64)
        x_te_arr = np.asarray(pca.transform(std.transform(x_te_arr)), dtype=np.float64)
    lo, hi = x_tr_arr.min(axis=0), x_tr_arr.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    return Split((x_tr_arr - lo) / span, y_tr_arr, (x_te_arr - lo) / span, y_te_arr)
