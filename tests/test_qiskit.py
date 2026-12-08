# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The same two circuits built a second time in Qiskit give the same states. Qiskit orders qubits the other way
round (qubit 0 is the least significant bit), so its statevector is compared after reversing the qubit order."""

from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from qvc import circuits

pytest.importorskip("qiskit")
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


def qiskit_vqc(x: npt.NDArray[np.float64], w: npt.NDArray[np.float64]) -> Any:
    layers, n, _ = w.shape
    qc = QuantumCircuit(n)
    for layer in range(layers):
        for i in range(n):
            qc.ry(float(np.pi * x[i]), i)
        for i in range(n):
            qc.rz(float(w[layer, i, 0]), i)
            qc.ry(float(w[layer, i, 1]), i)
        for a, b in circuits.ring(n):
            qc.cx(a, b)
    return qc


def qiskit_iqp(x: npt.NDArray[np.float64], bw: float, repeats: int) -> Any:
    n = len(x)
    a = bw * np.pi * x
    qc = QuantumCircuit(n)
    for _ in range(repeats):
        for i in range(n):
            qc.h(i)
        for i in range(n):
            qc.rz(float(a[i]), i)
        for i in range(n):
            for j in range(i + 1, n):
                qc.rzz(float(a[i] * a[j]), i, j)
    return qc


@pytest.mark.parametrize("n", [2, 3, 4])
def test_vqc_state_matches_qiskit(n: int) -> None:
    rng = np.random.default_rng(10 + n)
    x = rng.uniform(0, 1, n)
    w = rng.uniform(0, 2 * np.pi, (3, n, 2))
    import pennylane as qml

    dev_fn: Any = qml.device
    qnode_fn: Any = qml.qnode

    def _c() -> Any:
        circuits.vqc_ops(x, w, n, 3)
        return qml.state()

    ours = np.asarray(qnode_fn(dev_fn("default.qubit", wires=n))(_c)())
    theirs = Statevector(qiskit_vqc(x, w)).reverse_qargs().data
    np.testing.assert_allclose(ours, theirs, atol=1e-12)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_iqp_state_matches_qiskit(n: int) -> None:
    rng = np.random.default_rng(20 + n)
    x = rng.uniform(0, 1, n)
    ours = circuits.iqp_states(x, 0.5, 2)[0]
    theirs = Statevector(qiskit_iqp(x, 0.5, 2)).reverse_qargs().data
    assert abs(np.vdot(theirs, ours)) == pytest.approx(1.0, abs=1e-12)  # equal up to a global phase
