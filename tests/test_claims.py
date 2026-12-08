# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Every statement in the README's "What I found", "Run it" and "Limits" sections, checked against the result files.

Each test recomputes the claim from results/summary.json (or results/runs.json) and checks that the README quotes
the same numbers. If a rerun changes a result, the test that covers the affected sentence fails.
"""

import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from qvc import stats

ROOT = Path(__file__).resolve().parents[1]
S = json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))
RUNS = json.loads((ROOT / "results" / "runs.json").read_text(encoding="utf-8"))
README = (ROOT / "README.md").read_text(encoding="utf-8")
FOUND = README.split("## What I found")[1].split("## Run it")[0]
RUN_IT = README.split("## Run it")[1].split("## Limits")[0]
LIMITS = README.split("## Limits")[1].split("## Results")[0]
MAIN = S["main"]
SCALE = S["scaling"]
BC = MAIN["breast_cancer_4"]


def flat(text: str) -> str:
    return " ".join(text.split())


def has(section: str, *phrases: str) -> None:
    for p in phrases:
        assert p in flat(section), f"README does not say: {p!r}"


def pt(x: float) -> str:
    """A share as points or percent with one decimal, as the README writes it."""
    return f"{100 * x:.1f}"


def test_intro_matches_the_setup() -> None:
    assert S["config"]["seeds"] == 10
    assert {d["qubits"] for d in SCALE.values()} == {2, 4, 6, 8, 10}
    has(README.split("## What I found")[0], "over 10 train/test splits", "2 to 10 qubits")


def test_no_quantum_model_beat_the_best_classical_one() -> None:
    verdicts = {n: d["best_quantum_minus_best_classical"]["verdict"] for n, d in MAIN.items()}
    assert "higher" not in verdicts.values()
    assert verdicts["breast_cancer_4"] == "lower"
    assert all(v == "cannot tell" for n, v in verdicts.items() if n != "breast_cancer_4")
    b = BC["best_quantum_minus_best_classical"]
    has(FOUND, f"{pt(-b['mean'])} points worse (95 % interval {pt(b['low'])} to {pt(b['high'])})")


def test_breast_cancer_margin_is_negative() -> None:
    """The committed margin is the paired per-split difference, and the summary printer always quotes it."""
    import sys

    scripts = str(ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import make_tables

    recs = [r for r in RUNS["records"] if r["dataset"] == "breast_cancer_4"]
    quantum = [max(r["models"][m]["accuracy"] for m in ("vqc", "qk_svm")) for r in recs]
    classical = [max(r["models"][m]["accuracy"] for m in ("mlp", "rbf_svm", "logreg")) for r in recs]
    intended = float(np.mean(np.subtract(quantum, classical)))
    committed = BC["best_quantum_minus_best_classical"]
    # The file stores the mean of quantum minus classical. That is the statistic the interval describes.
    assert intended < 0
    assert round(intended, 4) == committed["mean"]
    assert committed["high"] < 0
    got = stats.paired(quantum, classical)
    assert got["high"] < 0
    assert round(got["mean"], 4) == committed["mean"]
    assert round(got["low"], 4) == committed["low"]
    assert round(got["high"], 4) == committed["high"]

    printed = make_tables.block(ROOT / "results")
    for name, row in MAIN.items():
        margin = row["best_quantum_minus_best_classical"]
        line = f"| {make_tables.NAMES[name]} | {make_tables.interval_pts(margin)}, {make_tables.wtl(margin)} |"
        assert line in printed
    assert make_tables.pts(committed["mean"]).startswith("-")
    assert make_tables.pts(committed["high"]).startswith("-")
    has(LIMITS, "always prints the paired difference", "On breast cancer that interval is negative")


def test_quantum_kernel_tracks_the_rbf_svm() -> None:
    diffs = [d["pairs_accuracy"]["qk_svm-rbf_svm"] for d in MAIN.values()]
    assert all(p["verdict"] == "cannot tell" for p in diffs)
    worst = max(abs(p["mean"]) for p in diffs)
    has(FOUND, f"within {pt(worst)} points")


def test_small_bandwidths_make_the_quantum_kernel_smooth() -> None:
    s4 = SCALE["breast_cancer_4"]
    assert s4["qk_bandwidth_median"] <= 0.2
    assert all(d["kernel_offdiag_mean"]["chosen"] > 0.9 for d in SCALE.values())
    has(
        FOUND,
        f"median {s4['qk_bandwidth_median']:g} on four qubits",
        f"average {s4['kernel_offdiag_mean']['chosen']:.3f} with a spread of {s4['kernel_offdiag_std']['chosen']:.3f}",
    )


def test_kernel_concentrates_at_bandwidth_1() -> None:
    means = [d["kernel_offdiag_mean"]["1.0"] for d in SCALE.values()]
    assert all(a > b for a, b in itertools.pairwise(means))
    has(FOUND, f"from {means[0]:.3f} at 2 qubits to {means[-1]:.3f} at 10")


def test_vqc_against_rbf_svm() -> None:
    v = {n: d["pairs_accuracy"]["vqc-rbf_svm"] for n, d in MAIN.items()}
    assert v["moons"]["verdict"] == "cannot tell"
    for n in ("iris", "breast_cancer_4", "circuit_labels"):
        assert v[n]["verdict"] == "lower"
    has(
        FOUND,
        f"iris ({pt(v['iris']['mean'])} points), breast cancer ({pt(v['breast_cancer_4']['mean'])}) "
        f"and circuit labels ({pt(v['circuit_labels']['mean'])}), and tied on moons",
    )


def test_vqc_beat_the_matched_mlp_once_on_moons() -> None:
    higher = [n for n, d in MAIN.items() if d["pairs_accuracy"]["vqc-mlp"]["verdict"] == "higher"]
    assert higher == ["moons"]
    p = MAIN["moons"]["pairs_accuracy"]["vqc-mlp"]
    has(FOUND, f"on moons, by {pt(p['mean'])} points ({pt(p['low'])} to {pt(p['high'])})")
    has(FOUND, f"With {MAIN['moons']['models']['mlp']['params']} parameters the MLP")


def test_vqc_has_the_worst_log_loss_on_breast_cancer() -> None:
    ll = {m: r["log_loss"]["mean"] for m, r in BC["models"].items()}
    others = [v for m, v in ll.items() if m != "vqc"]
    assert ll["vqc"] > max(others)
    has(
        FOUND,
        f"log loss {ll['vqc']:.3f}, where the other four models were between {min(others):.3f} and {max(others):.3f}",
    )


def test_circuit_labels_were_not_learned_by_the_vqc() -> None:
    c = MAIN["circuit_labels"]["models"]
    assert c["vqc"]["accuracy"]["mean"] < c["rbf_svm"]["accuracy"]["mean"]
    assert c["vqc"]["train_loss_final_mean"] > c["mlp"]["train_loss_final_mean"]
    has(
        FOUND,
        f"only {pt(c['vqc']['accuracy']['mean'])} %, against {pt(c['rbf_svm']['accuracy']['mean'])} % for the RBF SVM",
        f"stopped at {c['vqc']['train_loss_final_mean']:.3f}",
    )


def test_the_gap_grows_with_qubits() -> None:
    rows = list(SCALE.values())
    gaps = [r["pairs"]["vqc-mlp"] for r in rows]
    assert all(g["verdict"] == "lower" for g in gaps)
    assert gaps[-1]["mean"] < gaps[0]["mean"]
    mlp = [r["models"]["mlp"]["accuracy"]["mean"] for r in rows]
    vqc = [r["models"]["vqc"]["accuracy"]["mean"] for r in rows]
    has(
        FOUND,
        f"the MLP went from {pt(mlp[0])} % to {pt(mlp[-1])} %",
        f"the VQC stayed between {pt(min(vqc))} % and {pt(max(vqc))} %",
        f"grew from {pt(-gaps[0]['mean'])} to {pt(-gaps[-1]['mean'])}",
    )
    t_vqc = [r["vqc_seconds_refit_mean"] for r in rows]
    t_mlp = [r["mlp_seconds_refit_mean"] for r in rows]
    has(
        FOUND,
        f"{t_vqc[0]:.1f} s at 2 qubits and {t_vqc[-1]:,.0f} s at 10",
        f"the MLP took {min(t_mlp):.2f} to {max(t_mlp):.2f} s at every size",
    )


def test_the_one_quantum_win_in_the_scaling_study() -> None:
    higher = [(n, k) for n, d in SCALE.items() for k, p in d["pairs"].items() if p["verdict"] == "higher"]
    assert higher == [("breast_cancer_10", "qk_svm-rbf_svm")]
    p = SCALE["breast_cancer_10"]["pairs"]["qk_svm-rbf_svm"]
    has(
        FOUND,
        f"{pt(p['mean'])} points above the RBF SVM ({pt(p['low'])} to {pt(p['high'])}; {p['wins']} wins, "
        f"{p['ties']} ties, no loss)",
    )
    assert p["losses"] == 0
    assert 100 * p["mean"] < 100 * BC["one_test_point"]
    has(FOUND, f"one tumour is {pt(BC['one_test_point'])} points")
    m = SCALE["breast_cancer_10"]["models"]
    acc = {k: m[k]["accuracy"]["mean"] for k in ("mlp", "logreg", "qk_svm")}
    assert acc["mlp"] >= acc["qk_svm"] and acc["logreg"] >= acc["qk_svm"]
    has(FOUND, f"({pt(acc['mlp'])} % and {pt(acc['logreg'])} %, against {pt(acc['qk_svm'])} %)")
    has(FOUND, f"with {S['distinct_accuracy_comparisons']} paired comparisons")


def test_shots_hurt_the_kernel_far_more_than_the_vqc() -> None:
    v100 = BC["shots"]["vqc"]["100"]
    assert v100["accuracy_minus_exact"]["low"] < 0 < v100["accuracy_minus_exact"]["high"]
    has(FOUND, f"({pt(v100['accuracy_mean'])} % against {pt(BC['models']['vqc']['accuracy']['mean'])} % exact")
    k = BC["shots"]["qk_svm"]
    assert k["10000"]["accuracy_minus_exact"]["high"] < 0
    assert k["100"]["accuracy_minus_exact"]["high"] < 0
    has(
        FOUND,
        f"lost {pt(-k['10000']['accuracy_minus_exact']['mean'])} points at 10,000 shots per entry "
        f"({pt(k['10000']['accuracy_mean'])} % against {pt(BC['models']['qk_svm']['accuracy']['mean'])} %)",
        f"and {pt(-k['100']['accuracy_minus_exact']['mean'])} points at 100",
    )


def test_training_on_shots_and_its_cost() -> None:
    t = BC["shot_training"]["1000"]
    d = t["accuracy_minus_exact"]
    assert d["low"] < 0 < d["high"]
    has(FOUND, f"changed its accuracy by {pt(d['mean'])} points ({pt(d['low'])} to {pt(d['high'])})")
    circuits = S["qpu_cost"]["vqc_circuits_one_training"]
    assert t["shots_total"] == circuits * 1000
    has(FOUND, f"{circuits:,} circuits and {t['shots_total']:,} shots")


def test_noise_keeps_labels_and_breaks_probabilities() -> None:
    n = BC["noise"]["vqc"]
    exact = n["0"]
    worst = n["0.03"]
    assert worst["accuracy_minus_noiseless"]["low"] <= 0 <= worst["accuracy_minus_noiseless"]["high"]
    assert worst["log_loss_minus_noiseless"]["low"] > 0
    margins = [n[str(p)]["mean_abs_margin"] for p in S["config"]["noise_p"]]
    assert all(a > b for a, b in itertools.pairwise(margins))
    has(
        FOUND,
        "p = 0.03",
        f"({pt(worst['accuracy_mean'])} % against {pt(exact['accuracy_mean'])} %)",
        f"log loss went from {exact['log_loss_mean']:.3f} to {worst['log_loss_mean']:.3f}",
        f"the {S['coin_flip_log_loss']:.3f} of a coin flip",
    )


def test_run_time_statement() -> None:
    env = S["environment"]
    has(RUN_IT, f"took {S['run_minutes']} minutes with {env['workers']} worker processes")
    has(RUN_IT, f"{env['cpu_count']}-thread")
    assert "AMD" in env["processor"]
    total = sum(r["job_seconds"] for r in RUNS["records"])
    vqc_big = sum(r["models"]["vqc"]["seconds"] for r in RUNS["records"] if r["qubits"] in (8, 10))
    assert vqc_big > total / 2  # "most of it for the VQC at 8 and 10 qubits"


def test_limits_statements() -> None:
    assert max(d["qubits"] for d in SCALE.values()) == 10
    has(LIMITS, "at most 10 features after PCA")
    iris = MAIN["iris"]
    has(LIMITS, f"iris has {iris['n_test']} test flowers, so one flower is {pt(iris['one_test_point'])} points")
    assert S["config"]["layers"] == 3 and S["config"]["iqp_repeats"] == 2
    has(LIMITS, "3 re-uploading layers", "IQP, 2 repeats")
    assert len(S["config"]["shot_training"]) == 2
    has(LIMITS, "two shot counts")


@pytest.mark.parametrize("name", list(MAIN))
def test_records_and_summary_agree_on_accuracy(name: str) -> None:
    recs = [r for r in RUNS["records"] if r["dataset"] == name]
    for m, row in MAIN[name]["models"].items():
        assert row["accuracy"]["mean"] == pytest.approx(np.mean([r["models"][m]["accuracy"] for r in recs]), abs=1e-4)
