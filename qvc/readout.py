# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Readout-error measurement on moons, the smallest dataset in configs/full.json.

One stated probability, ``READOUT_P``. The channel is a symmetric bit-flip on each measured qubit, once,
immediately before the measurement. Gate noise is off, so the figure is that channel alone. Training follows
``qvc.run``: the VQC keeps the weights it learned without the channel, and the kernel SVM keeps the bandwidth
and C chosen without it, then refits on the readout Gram matrix. The classical models are trained in the same
job and are not given the channel.

The paired accuracy difference is, on each split, the better of the two quantum models after readout minus the
best of the three classical models. Probabilities are exact. The VQC readout channel runs on ``default.mixed``.
The kernel uses statevector probabilities mixed by the same bit-flip map, which a test checks against
``qml.BitFlip``. There are no shots. This is a classical simulator; it cannot show a speed-up.

    python -m qvc.readout
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from qvc import stats
from qvc.summary import MODELS as _SUMMARY_MODELS
from qvc.summary import QUANTUM as _SUMMARY_QUANTUM

ROOT = Path(__file__).resolve().parents[1]
READOUT_P = 0.01
DATASETS = "moons"
MODELS = tuple(_SUMMARY_MODELS)
QUANTUM = tuple(model for model in MODELS if model in _SUMMARY_QUANTUM)
CLASSICAL = tuple(model for model in MODELS if model not in _SUMMARY_QUANTUM)


def _block(a: list[float], b: list[float]) -> dict[str, Any]:
    """Paired a minus b, rounded the same way as results/summary.json, then the verdict on that rounding."""
    paired = stats.paired(a, b)
    out: dict[str, Any] = {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in paired.items()}
    out["verdict"] = stats.verdict(out)
    return out


def _label_accuracy(pred: Any, y: Any) -> float:
    return float(np.mean(np.asarray(pred) == np.asarray(y)))


def one_seed(seed: int, cfg: dict[str, Any], p_readout: float) -> dict[str, Any]:
    """Train every model on one moons split and score the quantum models again with readout error."""
    from qvc import data, kernels, models

    sp = data.split(DATASETS, cfg, seed)
    y_te = sp.y_test
    n = int(sp.x_train.shape[1])
    vqc = models.VQC(n, cfg["layers"])
    mlp = models.MLP(n, models.mlp_hidden(n, vqc.n_params))
    vqc_fit = models.fit_gradient_model(vqc, sp.x_train, sp.y_train, cfg, seed)
    mlp_fit = models.fit_gradient_model(mlp, sp.x_train, sp.y_train, cfg, seed)
    p_vqc = np.asarray(vqc.prob(sp.x_test, vqc_fit["weights"]), dtype=np.float64)
    p_mlp = np.asarray(mlp.prob(sp.x_test, mlp_fit["weights"]), dtype=np.float64)
    p_vqc_ro = np.asarray(vqc.prob(sp.x_test, vqc_fit["weights"], p_readout=p_readout), dtype=np.float64)

    qk = kernels.run_kernel_model("qk_svm", sp.x_train, sp.y_train, sp.x_test, cfg, seed)
    rbf = kernels.run_kernel_model("rbf_svm", sp.x_train, sp.y_train, sp.x_test, cfg, seed)
    logreg = kernels.run_logreg(sp.x_train, sp.y_train, sp.x_test, cfg, seed)
    k_tr, k_te = kernels.readout_grams(
        sp.x_train, sp.x_test, float(qk["bandwidth"]), int(cfg["iqp_repeats"]), p_readout
    )
    qk_pred, qk_prob = kernels.fit_svm(k_tr, k_te, sp.y_train, float(qk["C"]), seed)

    noiseless = {
        "vqc": models.accuracy(p_vqc, y_te),
        "mlp": models.accuracy(p_mlp, y_te),
        "qk_svm": _label_accuracy(qk["pred"], y_te),
        "rbf_svm": _label_accuracy(rbf["pred"], y_te),
        "logreg": _label_accuracy(logreg["pred"], y_te),
    }
    readout_accuracy = {
        "vqc": models.accuracy(p_vqc_ro, y_te),
        "qk_svm": _label_accuracy(qk_pred, y_te),
    }
    readout_log_loss = {
        "vqc": models.log_loss(p_vqc_ro, y_te),
        "qk_svm": models.log_loss(qk_prob, y_te),
    }
    best_q = max(readout_accuracy[m] for m in QUANTUM)
    best_c = max(noiseless[m] for m in CLASSICAL)
    return {
        "seed": seed,
        "noiseless_accuracy": noiseless,
        "readout_accuracy": readout_accuracy,
        "readout_log_loss": readout_log_loss,
        "best_quantum_accuracy": best_q,
        "best_classical_accuracy": best_c,
        "difference": best_q - best_c,
    }


def cache_dir(cfg: dict[str, Any], p_readout: float = READOUT_P, root: Path = ROOT) -> Path:
    """Cache directory keyed by the experiment config and readout probability."""
    payload = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    key = hashlib.sha256(payload).hexdigest()[:12]
    return root / ".cache" / f"readout-{DATASETS}-v1-{p_readout}-{key}"


def _job(args: tuple[int, dict[str, Any], float, str]) -> dict[str, Any]:
    seed, cfg, p_readout, cache = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    path = Path(cache) / f"{seed}.json"
    if path.exists():
        cached: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return cached
    rec = one_seed(seed, cfg, p_readout)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec), encoding="utf-8")
    return rec


def committed_moons_accuracy() -> dict[int, dict[str, float]]:
    runs = json.loads((ROOT / "results" / "runs.json").read_text(encoding="utf-8"))
    out: dict[int, dict[str, float]] = {}
    for rec in runs["records"]:
        if rec["dataset"] == DATASETS:
            out[int(rec["seed"])] = {m: float(rec["models"][m]["accuracy"]) for m in MODELS}
    return out


def assemble(records: list[dict[str, Any]], committed: dict[int, dict[str, float]]) -> dict[str, Any]:
    records = sorted(records, key=lambda r: int(r["seed"]))
    match = all(
        abs(r["noiseless_accuracy"][m] - committed[int(r["seed"])][m]) <= 1e-12 for r in records for m in MODELS
    )
    import pennylane

    return {
        "dataset": DATASETS,
        "config": "configs/full.json",
        "seeds": [int(r["seed"]) for r in records],
        "readout_p": READOUT_P,
        "gate_noise_p": 0.0,
        "readout_channel": "qml.BitFlip",
        "readout_where": "once, on each measured qubit, immediately before the measurement",
        "simulator": "analytic",
        "shots": "none",
        "devices": (
            "default.mixed for the VQC bit-flip channel; default.qubit statevector probabilities "
            "plus the same bit-flip map for the kernel"
        ),
        "classical_baseline": "best of mlp, rbf_svm, logreg on the same split, trained without readout",
        "quantum_side": (
            "best of vqc and qk_svm after the readout channel; "
            "weights and SVM hyperparameters from the noiseless training"
        ),
        "note": "Classical simulator only. This measurement does not show a speed-up.",
        "noiseless_accuracies_match_committed_runs": match,
        "paired_accuracy_difference": _block(
            [float(r["best_quantum_accuracy"]) for r in records],
            [float(r["best_classical_accuracy"]) for r in records],
        ),
        "vqc_minus_mlp": _block(
            [float(r["readout_accuracy"]["vqc"]) for r in records],
            [float(r["noiseless_accuracy"]["mlp"]) for r in records],
        ),
        "qk_svm_minus_rbf_svm": _block(
            [float(r["readout_accuracy"]["qk_svm"]) for r in records],
            [float(r["noiseless_accuracy"]["rbf_svm"]) for r in records],
        ),
        "records": records,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "pennylane": pennylane.__version__,
            "numpy": np.__version__,
        },
    }


def main() -> None:
    cfg = json.loads((ROOT / "configs" / "full.json").read_text(encoding="utf-8"))
    cache = cache_dir(cfg, READOUT_P, ROOT)
    cache.mkdir(parents=True, exist_ok=True)
    jobs = [(seed, cfg, READOUT_P, str(cache)) for seed in range(int(cfg["seeds"]))]
    workers = min(len(jobs), max(1, (os.cpu_count() or 2) - 2))
    t0 = time.perf_counter()
    records: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_job, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            records.append(rec)
            print(f"[{i}/{len(jobs)}] moons seed {rec['seed']}", flush=True)
    result = assemble(records, committed_moons_accuracy())
    result["wall_seconds"] = round(time.perf_counter() - t0, 1)
    result["workers"] = workers
    out = ROOT / "results" / "readout_moons.json"
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    diff = result["paired_accuracy_difference"]
    print(
        f"wrote {out}: paired accuracy difference {diff['mean']} ({diff['low']} to {diff['high']}), {diff['verdict']}",
        flush=True,
    )
    print(f"noiseless accuracies match committed runs: {result['noiseless_accuracies_match_committed_runs']}")


if __name__ == "__main__":
    main()
