# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Turn results/runs.json into results/summary.json: means, paired differences with intervals, the shot, noise and
scaling studies, and the cost of the same runs on a QPU. Every figure in the README comes from this file.

    python -m qvc.summary --results results
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from qvc import stats

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["vqc", "qk_svm", "mlp", "rbf_svm", "logreg"]
QUANTUM = {"vqc", "qk_svm"}
PAIRS = [("vqc", "mlp"), ("qk_svm", "rbf_svm"), ("vqc", "rbf_svm"), ("qk_svm", "logreg")]


def r4(x: Any) -> float | None:
    return None if x is None else round(float(x), 4)


def _by(records: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    return [r for r in records if r["dataset"] == name]


def model_table(recs: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in MODELS:
        acc = [r["models"][m]["accuracy"] for r in recs]
        ll = [r["models"][m]["log_loss"] for r in recs]
        sec = [r["models"][m]["seconds"] for r in recs]
        row: dict[str, Any] = {
            "accuracy": {k: v if k == "n" else r4(v) for k, v in stats.mean_interval(acc).items()},
            "log_loss": {k: v if k == "n" else r4(v) for k, v in stats.mean_interval(ll).items()},
            "seconds_mean": r4(np.mean(sec)),
        }
        if "params" in recs[0]["models"][m]:
            row["params"] = recs[0]["models"][m]["params"]
            # loss curve logged at steps 1, 25, 50, ..., 200: the middle entry is step 100, the last the final step
            half = [c[len(c) // 2] for c in (r["models"][m]["train_loss_curve"] for r in recs)]
            row["train_loss_half_mean"] = r4(np.mean(half))
            row["train_loss_final_mean"] = r4(np.mean([r["models"][m]["train_loss_curve"][-1] for r in recs]))
            lrs = [r["models"][m]["lr"] for r in recs]
            row["lr_counts"] = {str(v): lrs.count(v) for v in sorted(set(lrs))}
        if "bandwidth" in recs[0]["models"][m]:
            bws = [r["models"][m]["bandwidth"] for r in recs]
            row["bandwidth_counts"] = {str(v): bws.count(v) for v in sorted(set(bws))}
        out[m] = row
    return out


def pair_table(recs: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for a, b in PAIRS:
        p = stats.paired([r["models"][a][metric] for r in recs], [r["models"][b][metric] for r in recs])
        p = {k: r4(v) if isinstance(v, float) else v for k, v in p.items()}
        p["verdict"] = stats.verdict(p)
        out[f"{a}-{b}"] = p
    return out


def best_classical(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """For every seed, the best of the three classical models against the better of the two quantum ones. The
    choice per seed uses the test score, so this favours neither side: both get their best on that split."""
    q = [max(r["models"][m]["accuracy"] for m in QUANTUM) for r in recs]
    c = [max(r["models"][m]["accuracy"] for m in MODELS if m not in QUANTUM) for r in recs]
    p = stats.paired(q, c)
    p = {k: r4(v) if isinstance(v, float) else v for k, v in p.items()}
    p["verdict"] = stats.verdict(p)
    return p


def shots_table(recs: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in ("vqc", "qk_svm"):
        exact = [r["models"][m]["accuracy"] for r in recs]
        rows: dict[str, Any] = {}
        for s in cfg["shots"]:
            acc = [r["shots"][m][str(s)]["accuracy"] for r in recs]
            ll = [r["shots"][m][str(s)]["log_loss"] for r in recs]
            p = stats.paired(acc, exact)
            row: dict[str, Any] = {
                "accuracy_mean": r4(np.mean(acc)),
                "log_loss_mean": r4(np.mean(ll)),
                "accuracy_minus_exact": {k: r4(p[k]) for k in ("mean", "low", "high")},
            }
            if m == "qk_svm":
                row["zero_share_test"] = r4(np.mean([r["shots"][m][str(s)]["zero_share_test"] for r in recs]))
            rows[str(s)] = row
        out[m] = rows
    return out


def noise_table(recs: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in ("vqc", "qk_svm"):
        exact_acc = [r["models"][m]["accuracy"] for r in recs]
        exact_ll = [r["models"][m]["log_loss"] for r in recs]
        rows: dict[str, Any] = {"0": {"accuracy_mean": r4(np.mean(exact_acc)), "log_loss_mean": r4(np.mean(exact_ll))}}
        for p_noise in cfg["noise_p"]:
            key = str(p_noise)
            acc = [r["noise"][m][key]["accuracy"] for r in recs]
            ll = [r["noise"][m][key]["log_loss"] for r in recs]
            pa, pl = stats.paired(acc, exact_acc), stats.paired(ll, exact_ll)
            row: dict[str, Any] = {
                "accuracy_mean": r4(np.mean(acc)),
                "log_loss_mean": r4(np.mean(ll)),
                "accuracy_minus_noiseless": {k: r4(pa[k]) for k in ("mean", "low", "high")},
                "log_loss_minus_noiseless": {k: r4(pl[k]) for k in ("mean", "low", "high")},
            }
            if m == "vqc":
                row["mean_abs_margin"] = r4(np.mean([r["noise"][m][key]["mean_abs_margin"] for r in recs]))
            else:
                row["diag_mean"] = r4(np.mean([r["noise"][m][key]["diag_mean"] for r in recs]))
                row["offdiag_mean"] = r4(np.mean([r["noise"][m][key]["offdiag_mean"] for r in recs]))
            rows[key] = row
        out[m] = rows
    return out


def shot_training_table(recs: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    exact = [r["models"]["vqc"]["accuracy"] for r in recs]
    out: dict[str, Any] = {}
    for s in cfg["shot_training"]:
        acc = [r["shot_training"][str(s)]["accuracy"] for r in recs]
        p = stats.paired(acc, exact)
        out[str(s)] = {
            "accuracy_mean": r4(np.mean(acc)),
            "log_loss_mean": r4(np.mean([r["shot_training"][str(s)]["log_loss"] for r in recs])),
            "accuracy_minus_exact": {k: r4(p[k]) for k in ("mean", "low", "high")},
            "shots_total": recs[0]["shot_training"][str(s)]["shots_total"],
            "seconds_mean": r4(np.mean([r["shot_training"][str(s)]["seconds"] for r in recs])),
        }
    return out


def scaling_table(records: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in cfg["scaling_datasets"]:
        recs = _by(records, name)
        n = recs[0]["qubits"]
        row: dict[str, Any] = {
            "qubits": n,
            "amplitudes": 2**n,
            "models": model_table(recs),
            "pairs": pair_table(recs, "accuracy"),
        }
        bws = [*(str(b) for b in cfg["qk_bandwidths"]), "chosen"]
        row["kernel_offdiag_std"] = {bw: r4(np.mean([r["kernel"][bw]["std"] for r in recs])) for bw in bws}
        row["kernel_offdiag_mean"] = {bw: r4(np.mean([r["kernel"][bw]["mean"] for r in recs])) for bw in bws}
        row["qk_bandwidth_median"] = r4(np.median([r["models"]["qk_svm"]["bandwidth"] for r in recs]))
        row["vqc_seconds_refit_mean"] = r4(np.mean([r["models"]["vqc"]["seconds_refit"] for r in recs]))
        row["mlp_seconds_refit_mean"] = r4(np.mean([r["models"]["mlp"]["seconds_refit"] for r in recs]))
        out[name] = row
    return out


def qpu_cost(records: list[dict[str, Any]], cfg: dict[str, Any], name: str) -> dict[str, Any]:
    """Circuit runs a QPU would need for the work the simulator did on one split of `name`."""
    r = _by(records, name)[0]
    n_tr, n_te, params = r["n_train"], r["n_test"], r["models"]["vqc"]["params"]
    # parameter shift: per sample and step, one plain circuit and two shifted ones per weight
    vqc_train = cfg["steps"] * n_tr * (2 * params + 1)
    kernel = n_tr * (n_tr - 1) // 2 + n_te * n_tr  # one compute-uncompute circuit per Gram entry
    return {
        "dataset": name,
        "n_train": n_tr,
        "n_test": n_te,
        "vqc_params": params,
        "vqc_circuits_one_training": vqc_train,
        "kernel_circuits_one_bandwidth": kernel,
        "kernel_circuits_search": kernel * len(cfg["qk_bandwidths"]),
    }


def summarise(runs: dict[str, Any], env: dict[str, Any]) -> dict[str, Any]:
    cfg, records = runs["config"], runs["records"]
    main: dict[str, Any] = {}
    for name in cfg["main_datasets"]:
        recs = _by(records, name)
        main[name] = {
            "qubits": recs[0]["qubits"],
            "n_train": recs[0]["n_train"],
            "n_test": recs[0]["n_test"],
            "one_test_point": r4(1 / recs[0]["n_test"]),
            "seeds": len(recs),
            "models": model_table(recs),
            "pairs_accuracy": pair_table(recs, "accuracy"),
            "pairs_log_loss": pair_table(recs, "log_loss"),
            "best_quantum_minus_best_classical": best_classical(recs),
            "shots": shots_table(recs, cfg),
            "noise": noise_table(recs, cfg),
            "shot_training": shot_training_table(recs, cfg),
        }
    lost = {
        pair: sum(main[d]["pairs_accuracy"][pair]["verdict"] == "lower" for d in main)
        for pair in main[cfg["main_datasets"][0]]["pairs_accuracy"]
    }
    won = {
        pair: sum(main[d]["pairs_accuracy"][pair]["verdict"] == "higher" for d in main)
        for pair in main[cfg["main_datasets"][0]]["pairs_accuracy"]
    }
    from qvc import data

    sizes: dict[str, Any] = {}
    for name in cfg["main_datasets"]:
        x, y = data.raw_dataset(name, cfg)
        sizes[name] = {"samples": len(y), "features": x.shape[1], "share_class_1": r4(y.mean())}
    distinct = {(r["dataset"], pair) for r in records for pair in (f"{a}-{b}" for a, b in PAIRS)}
    cost_set = "breast_cancer_4" if "breast_cancer_4" in cfg["main_datasets"] else cfg["main_datasets"][0]
    return {
        "datasets": sizes,
        "main": main,
        "datasets_where_quantum_is_lower": lost,
        "datasets_where_quantum_is_higher": won,
        "scaling": scaling_table(records, cfg),
        "qpu_cost": qpu_cost(records, cfg, cost_set),
        "environment": env,
        "run_minutes": round(env.get("wall_seconds", 0) / 60),
        "distinct_accuracy_comparisons": len(distinct),
        "coin_flip_log_loss": r4(np.log(2)),
        "level": stats.LEVEL,
        "config": cfg,
    }


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    args = ap.parse_args(argv)
    res = Path(args.results)
    runs = json.loads((res / "runs.json").read_text(encoding="utf-8"))
    env = json.loads((res / "environment.json").read_text(encoding="utf-8"))
    (res / "summary.json").write_text(json.dumps(summarise(runs, env), indent=1), encoding="utf-8")
    print(f"wrote {res / 'summary.json'}")


if __name__ == "__main__":
    main()
