"""The same two circuits built a second time in Qiskit give the same states. Qiskit orders qubits the other way
round (qubit 0 is the least significant bit), so its statevector is compared after reversing the qubit order."""

import numpy as np
import pytest

from qvc import circuits

qiskit = pytest.importorskip("qiskit")
from qiskit import QuantumCircuit  # noqa: E402
from qiskit.quantum_info import Statevector  # noqa: E402


def qiskit_vqc(x, w):
    layers, n, _ = w.shape
    qc = QuantumCircuit(n)
    for layer in range(layers):
        for i in range(n):
            qc.ry(np.pi * x[i], i)
        for i in range(n):
            qc.rz(w[layer, i, 0], i)
            qc.ry(w[layer, i, 1], i)
        for a, b in circuits.ring(n):
            qc.cx(a, b)
    return qc


def qiskit_iqp(x, bw, repeats):
    n = len(x)
    a = bw * np.pi * x
    qc = QuantumCircuit(n)
    for _ in range(repeats):
        for i in range(n):
            qc.h(i)
        for i in range(n):
            qc.rz(a[i], i)
        for i in range(n):
            for j in range(i + 1, n):
                qc.rzz(a[i] * a[j], i, j)
    return qc


@pytest.mark.parametrize("n", [2, 3, 4])
def test_vqc_state_matches_qiskit(n):
    rng = np.random.default_rng(10 + n)
    x = rng.uniform(0, 1, n)
    w = rng.uniform(0, 2 * np.pi, (3, n, 2))
    import pennylane as qml

    @qml.qnode(qml.device("default.qubit", wires=n))
    def c():
        circuits.vqc_ops(x, w, n, 3)
        return qml.state()

    ours = np.asarray(c())
    theirs = Statevector(qiskit_vqc(x, w)).reverse_qargs().data
    np.testing.assert_allclose(ours, theirs, atol=1e-12)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_iqp_state_matches_qiskit(n):
    rng = np.random.default_rng(20 + n)
    x = rng.uniform(0, 1, n)
    ours = circuits.iqp_states(x, 0.5, 2)[0]
    theirs = Statevector(qiskit_iqp(x, 0.5, 2)).reverse_qargs().data
    assert abs(np.vdot(theirs, ours)) == pytest.approx(1.0, abs=1e-12)  # equal up to a global phase
