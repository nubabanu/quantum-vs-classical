# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""An independent statevector simulator in plain NumPy (full matrices, wire 0 = most significant bit, the PennyLane
convention). The tests build the same circuits here and in PennyLane and compare the results."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations
from typing import Any

import numpy as np
import numpy.typing as npt

ComplexArray = npt.NDArray[np.complex128]

I2: ComplexArray = np.eye(2, dtype=np.complex128)
X: ComplexArray = np.array([[0, 1], [1, 0]], dtype=np.complex128)
Z: ComplexArray = np.diag([1.0, -1.0]).astype(np.complex128)
H: ComplexArray = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2)
P0: ComplexArray = np.diag([1.0, 0.0]).astype(np.complex128)
P1: ComplexArray = np.diag([0.0, 1.0]).astype(np.complex128)


def ry(t: float) -> ComplexArray:
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def rz(t: float) -> ComplexArray:
    return np.asarray(np.diag([np.exp(-0.5j * t), np.exp(0.5j * t)]), dtype=np.complex128)


def _kron_all(mats: Sequence[ComplexArray]) -> ComplexArray:
    out = mats[0]
    for m in mats[1:]:
        out = np.asarray(np.kron(out, m), dtype=np.complex128)
    return out


def on(n: int, wire: int, g: ComplexArray) -> ComplexArray:
    return _kron_all([g if w == wire else I2 for w in range(n)])


def cnot(n: int, a: int, b: int) -> ComplexArray:
    term0 = _kron_all([P0 if w == a else I2 for w in range(n)])
    term1 = _kron_all([P1 if w == a else (X if w == b else I2) for w in range(n)])
    return np.asarray(term0 + term1, dtype=np.complex128)


def zz(n: int, a: int, b: int, phi: float) -> ComplexArray:
    """exp(-i phi/2 Z_a Z_b), diagonal."""
    signs = np.array([1.0])
    for w in range(n):
        signs = np.kron(signs, np.array([1.0, -1.0]) if w in (a, b) else np.ones(2))
    return np.asarray(np.diag(np.exp(-0.5j * phi * signs)), dtype=np.complex128)


def ring(n: int) -> list[tuple[int, int]]:
    if n == 1:
        return []
    if n == 2:
        return [(0, 1)]
    return [(i, (i + 1) % n) for i in range(n)]


def vqc_state(
    x: Sequence[float] | npt.NDArray[np.floating[Any]], weights: npt.NDArray[np.floating[Any]]
) -> ComplexArray:
    layers, n, _ = weights.shape
    psi = np.zeros(2**n, dtype=np.complex128)
    psi[0] = 1
    for layer in range(layers):
        for i in range(n):
            psi = on(n, i, ry(float(np.pi * x[i]))) @ psi
        for i in range(n):
            psi = on(n, i, rz(float(weights[layer, i, 0]))) @ psi
            psi = on(n, i, ry(float(weights[layer, i, 1]))) @ psi
        for a, b in ring(n):
            psi = cnot(n, a, b) @ psi
    return psi


def iqp_state(x: Sequence[float] | npt.NDArray[np.floating[Any]], bandwidth: float, repeats: int) -> ComplexArray:
    n = len(x)
    a = bandwidth * np.pi * np.asarray(x, dtype=np.float64)
    psi = np.zeros(2**n, dtype=np.complex128)
    psi[0] = 1
    for _ in range(repeats):
        for i in range(n):
            psi = on(n, i, H) @ psi
        for i in range(n):
            psi = on(n, i, rz(float(a[i]))) @ psi
        for i, j in combinations(range(n), 2):
            psi = zz(n, i, j, float(a[i] * a[j])) @ psi
    return psi


def expval_z0(psi: ComplexArray) -> float:
    n = int(np.log2(len(psi)))
    return float(np.real(psi.conj() @ on(n, 0, Z) @ psi))
