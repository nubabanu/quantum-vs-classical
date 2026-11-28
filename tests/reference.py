"""An independent statevector simulator in plain NumPy (full matrices, wire 0 = most significant bit, the PennyLane
convention). The tests build the same circuits here and in PennyLane and compare the results."""

from __future__ import annotations

from functools import reduce
from itertools import combinations

import numpy as np

I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.diag([1.0, -1.0]).astype(complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
P0 = np.diag([1.0, 0.0]).astype(complex)
P1 = np.diag([0.0, 1.0]).astype(complex)


def ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def rz(t):
    return np.diag([np.exp(-0.5j * t), np.exp(0.5j * t)])


def on(n, wire, g):
    return reduce(np.kron, [g if w == wire else I2 for w in range(n)])


def cnot(n, a, b):
    return reduce(np.kron, [P0 if w == a else I2 for w in range(n)]) + reduce(
        np.kron, [P1 if w == a else (X if w == b else I2) for w in range(n)]
    )


def zz(n, a, b, phi):
    """exp(-i phi/2 Z_a Z_b), diagonal."""
    signs = np.array([1.0])
    for w in range(n):
        signs = np.kron(signs, np.array([1.0, -1.0]) if w in (a, b) else np.ones(2))
    return np.diag(np.exp(-0.5j * phi * signs))


def ring(n):
    if n == 1:
        return []
    if n == 2:
        return [(0, 1)]
    return [(i, (i + 1) % n) for i in range(n)]


def vqc_state(x, weights):
    layers, n, _ = weights.shape
    psi = np.zeros(2**n, dtype=complex)
    psi[0] = 1
    for layer in range(layers):
        for i in range(n):
            psi = on(n, i, ry(np.pi * x[i])) @ psi
        for i in range(n):
            psi = on(n, i, rz(weights[layer, i, 0])) @ psi
            psi = on(n, i, ry(weights[layer, i, 1])) @ psi
        for a, b in ring(n):
            psi = cnot(n, a, b) @ psi
    return psi


def iqp_state(x, bandwidth, repeats):
    n = len(x)
    a = bandwidth * np.pi * np.asarray(x)
    psi = np.zeros(2**n, dtype=complex)
    psi[0] = 1
    for _ in range(repeats):
        for i in range(n):
            psi = on(n, i, H) @ psi
        for i in range(n):
            psi = on(n, i, rz(a[i])) @ psi
        for i, j in combinations(range(n), 2):
            psi = zz(n, i, j, a[i] * a[j]) @ psi
    return psi


def expval_z0(psi):
    n = int(np.log2(len(psi)))
    return float(np.real(psi.conj() @ on(n, 0, Z) @ psi))
