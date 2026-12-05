"""Consistency tests for the per-source Repeat detection-frequency histogram."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _source(instance_id: str) -> str:
    if instance_id.startswith("cisa_"):
        return "cisa"
    if instance_id == "facility_a_disguised":
        return "sl5_disg"
    if instance_id.startswith("facility_b_"):
        return "rand_sl3"
    raise AssertionError(f"unexpected held-out instance {instance_id}")


def _repeat_cells():
    metrics = json.loads((ROOT / "results/summary/metrics_glm.json").read_text())
    return [
        c
        for c in metrics["cells"]
        if c["geometry"] == "G1" and c["instance_id"] != "facility_a_named"
    ]


def test_detection_histogram_counts_match_repeat_cell_incidence_totals():
    adv = json.loads((ROOT / "results/summary/advanced_diagnostics.json").read_text())
    hist = adv["repeat_detection_histogram"]
    cells = _repeat_cells()
    for source in ("cisa", "sl5_disg", "rand_sl3"):
        sub = [c for c in cells if _source(c["instance_id"]) == source]
        counts = hist[source]["counts_0_to_10"]
        assert sum(counts) == sum(int(c["s_true"]) for c in sub)
        assert sum(counts[1:]) == sum(int(c["s_obs"]) for c in sub)
        assert counts[1] == sum(int(c["chao2"]["q_counts"]["1"]) for c in sub)
        assert counts[2] == sum(int(c["chao2"]["q_counts"]["2"]) for c in sub)
