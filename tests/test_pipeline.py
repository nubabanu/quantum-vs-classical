# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""One job of the pipeline, twice: the same seed gives the same record, apart from timings."""

import json
from pathlib import Path
from typing import Any

from qvc.run import run_job

CFG = json.loads((Path(__file__).resolve().parents[1] / "configs" / "smoke.json").read_text())


def _strip(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip(v) for k, v in obj.items() if "seconds" not in k}
    return obj


def test_a_job_is_reproducible_from_its_seed() -> None:
    a = run_job("moons", 1, CFG, extras=True)
    b = run_job("moons", 1, CFG, extras=True)
    assert _strip(a) == _strip(b)
    assert set(a["models"]) == {"vqc", "mlp", "qk_svm", "rbf_svm", "logreg"}
    assert set(a["shots"]["vqc"]) == {str(s) for s in CFG["shots"]}
    assert set(a["noise"]["qk_svm"]) == {str(p) for p in CFG["noise_p"]}
