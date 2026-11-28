"""The two models trained by gradient descent: the VQC and a small MLP with about the same number of parameters.

Both go through the same code: the same loss (binary cross-entropy on p(y=1)), the same Adam, the same number of
full-batch steps, the same learning-rate grid chosen on the same validation split, and the same refit on the
whole training part. The only thing that differs is the function from (x, weights) to p(y=1).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as onp
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.model_selection import train_test_split

from qvc import circuits

EPS = 1e-7
CHUNK_AMPLITUDES = 2**17  # rows x 2**n amplitudes per gradient chunk of the VQC


def bce(p, y):
    p = pnp.clip(p, EPS, 1 - EPS)
    return -pnp.mean(y * pnp.log(p) + (1 - y) * pnp.log(1 - p))


def adam(loss, w0, lr: float, steps: int, grad=None, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8):
    """Plain Adam (Kingma and Ba 2015) on a flat weight vector. Returns the final weights and the loss curve
    (steps 1, 25, 50, ...)."""
    grad = grad or qml.grad(loss)
    w = pnp.array(onp.array(w0, dtype=float), requires_grad=True)
    m = onp.zeros_like(w0, dtype=float)
    v = onp.zeros_like(w0, dtype=float)
    curve = []
    for t in range(1, steps + 1):
        g = onp.asarray(grad(w))
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        step = lr * (m / (1 - b1**t)) / (onp.sqrt(v / (1 - b2**t)) + eps)
        w = pnp.array(onp.asarray(w) - step, requires_grad=True)
        if t == 1 or t % 25 == 0 or t == steps:
            curve.append(float(loss(w)))
    return onp.asarray(w), curve


@dataclass(frozen=True)
class VQC:
    n: int
    layers: int

    name = "vqc"

    @property
    def n_params(self) -> int:
        return circuits.vqc_param_count(self.n, self.layers)

    def init(self, rng: onp.random.Generator) -> onp.ndarray:
        return rng.uniform(0, 2 * onp.pi, size=self.n_params)

    def prob(self, x, w, p_noise: float = 0.0):
        return circuits.vqc_prob(x, w, self.n, self.layers, p_noise)


def mlp_hidden(d: int, target: int) -> int:
    """Hidden width whose parameter count h * (d + 2) + 1 is closest to the target (ties: the smaller net)."""
    return min(range(1, 1000), key=lambda h: (abs(h * (d + 2) + 1 - target), h))


@dataclass(frozen=True)
class MLP:
    d: int
    hidden: int

    name = "mlp"

    @property
    def n_params(self) -> int:
        return self.hidden * (self.d + 2) + 1

    def init(self, rng: onp.random.Generator) -> onp.ndarray:
        d, h = self.d, self.hidden
        lim1, lim2 = onp.sqrt(6 / (d + h)), onp.sqrt(6 / (h + 1))  # Glorot uniform, zero biases
        return onp.concatenate([rng.uniform(-lim1, lim1, d * h), onp.zeros(h), rng.uniform(-lim2, lim2, h), [0.0]])

    def prob(self, x, w, p_noise: float = 0.0):
        d, h = self.d, self.hidden
        w1 = w[: d * h].reshape(d, h)
        b1 = w[d * h : d * h + h]
        w2 = w[d * h + h : d * h + 2 * h]
        b2 = w[-1]
        z = pnp.dot(pnp.tanh(pnp.dot(x, w1) + b1), w2) + b2
        return 1.0 / (1.0 + pnp.exp(-z))


def accuracy(p, y) -> float:
    return float(onp.mean((onp.asarray(p) > 0.5).astype(int) == y))


def log_loss(p, y) -> float:
    p = onp.clip(onp.asarray(p, dtype=float), EPS, 1 - EPS)
    return float(-onp.mean(y * onp.log(p) + (1 - y) * onp.log(1 - p)))


def brier(p, y) -> float:
    return float(onp.mean((onp.asarray(p, dtype=float) - y) ** 2))


def shot_gradient(model: VQC, x, y, w, shots: int, rng: onp.random.Generator):
    """The loss gradient a QPU would deliver. Every weight sits in one RZ or RY gate, so the parameter-shift rule
    dp/dw_k = (p(w + pi/2 e_k) - p(w - pi/2 e_k)) / 2 is exact; each of the 2P + 1 circuits per sample is read
    `shots` times. The BCE factor dL/dp uses the unshifted estimate, kept away from 0 and 1 by half a shot."""
    p_count, n_rows = model.n_params, len(x)
    shifts = onp.vstack([onp.zeros(p_count), (onp.pi / 2) * onp.eye(p_count), -(onp.pi / 2) * onp.eye(p_count)])
    wb = onp.repeat(w[None, :] + shifts, n_rows, axis=0).reshape(-1, model.layers, model.n, 2)
    xb = onp.tile(x, (2 * p_count + 1, 1))
    z = onp.asarray(circuits.vqc_qnode(model.n, model.layers, 0.0)(xb, wb))
    p = onp.clip((1.0 - z) / 2.0, 0, 1).reshape(2 * p_count + 1, n_rows)
    p_hat = rng.binomial(shots, p) / shots
    pc = onp.clip(p_hat[0], 0.5 / shots, 1 - 0.5 / shots)
    dl_dp = (pc - y) / (pc * (1 - pc)) / n_rows
    dp_dw = (p_hat[1 : p_count + 1] - p_hat[p_count + 1 :]) / 2
    return dp_dw @ dl_dp


def train_vqc_with_shots(model: VQC, x, y, w0, lr: float, steps: int, shots: int, seed: int):
    """Adam as in `adam`, but every gradient comes from `shot_gradient`. Returns the weights and the number of
    circuit runs (shots included) the training would take on a QPU."""
    rng = onp.random.default_rng([seed, shots, 3])
    b1, b2, eps = 0.9, 0.999, 1e-8
    w = onp.array(w0, dtype=float)
    m, v = onp.zeros_like(w), onp.zeros_like(w)
    for t in range(1, steps + 1):
        g = shot_gradient(model, x, y, w, shots, rng)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        w = w - lr * (m / (1 - b1**t)) / (onp.sqrt(v / (1 - b2**t)) + eps)
    return w, steps * (2 * model.n_params + 1) * len(x) * shots


def loss_and_grad(model, x, y):
    """Mean BCE over all rows and its gradient. For many qubits the rows are split into chunks whose gradients are
    added with weights len(chunk) / len(x): the same full-batch gradient, with less memory for the simulator."""

    def loss(w):
        return bce(model.prob(x, w), y)

    rows = len(x) if not isinstance(model, VQC) else max(1, CHUNK_AMPLITUDES // 2**model.n)
    if rows >= len(x):
        return loss, qml.grad(loss)
    parts = [(x[i : i + rows], y[i : i + rows]) for i in range(0, len(x), rows)]
    grads = [qml.grad(lambda w, xc=xc, yc=yc: bce(model.prob(xc, w), yc)) for xc, yc in parts]

    def grad(w):
        return sum(len(yc) / len(y) * onp.asarray(g(w)) for g, (_, yc) in zip(grads, parts, strict=True))

    return loss, grad


def fit_gradient_model(model, x_train, y_train, cfg: dict, seed: int):
    """Choose the learning rate on a validation split, then refit on the whole training part from the same start."""
    t0 = time.perf_counter()
    x_fit, x_val, y_fit, y_val = train_test_split(
        x_train, y_train, test_size=cfg["val_size"], stratify=y_train, random_state=seed
    )
    w0 = model.init(onp.random.default_rng(seed))
    scores = []
    for lr in cfg["lr_grid"]:
        loss, grad = loss_and_grad(model, x_fit, y_fit)
        w, _ = adam(loss, w0, lr, cfg["steps"], grad)
        p_val = onp.asarray(model.prob(x_val, w))
        scores.append((-accuracy(p_val, y_val), log_loss(p_val, y_val), lr))
    best_lr = min(scores)[2]
    t1 = time.perf_counter()
    loss, grad = loss_and_grad(model, x_train, y_train)
    w, curve = adam(loss, w0, best_lr, cfg["steps"], grad)
    t2 = time.perf_counter()
    return {
        "weights": w,
        "w0": w0,
        "lr": best_lr,
        "train_loss_curve": curve,
        "seconds_select": t1 - t0,
        "seconds_refit": t2 - t1,
    }
