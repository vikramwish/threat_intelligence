"""Consistency tests for the generated inputs behind the paper figures."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results" / "summary"


def _load(name: str) -> dict:
    return json.loads((SUMMARY / name).read_text(encoding="utf-8"))


def _registry() -> dict:
    entries = json.loads((ROOT / "results" / "registry.json").read_text(encoding="utf-8"))[
        "entries"
    ]
    return entries if isinstance(entries, dict) else {e["key"]: e for e in entries}


def test_per_instance_gains_average_to_registered_instance_level_means():
    gains = _load("reviewer_revision.json")["per_instance_gains"]
    contrasts = _load("ws5_clustered_stats.json")["contrasts"]
    reg = _registry()
    assert len(gains) == int(contrasts["probe_vs_repeat"]["n_clusters"])
    for field, ckey, rkey in (
        ("probe_minus_repeat_pp", "probe_vs_repeat", "ws5_probe_vs_repeat_delta_pp"),
        ("lenses_minus_repeat_pp", "lenses_vs_repeat", "ws5_lenses_vs_repeat_delta_pp"),
    ):
        mean_pp = sum(float(g[field]) for g in gains) / len(gains)
        assert mean_pp == pytest.approx(float(contrasts[ckey]["mean"]) * 100.0, abs=1e-9)
        assert mean_pp == pytest.approx(float(reg[rkey]["value"]), abs=0.005)
        assert reg[rkey]["formatted"] == f"{mean_pp:+.1f}~pp"


def test_per_arm_bootstrap_means_equal_table5_means():
    arms = _load("reviewer_revision.json")["e1_efficiency"]["arms"]
    table5 = _load("e1_passive_baselines.json")["arms"]
    assert set(arms) == set(table5)
    for arm, row in arms.items():
        assert row["mean_recall"] == pytest.approx(table5[arm]["mean_recall"], abs=5e-5)
        assert row["mean_completion_tokens"] == pytest.approx(
            table5[arm]["mean_completion_tokens"], abs=0.05
        )
        assert row["recall_ci_low"] <= row["mean_recall"] <= row["recall_ci_high"]


def test_lenses_minus_repeat_tok_matches_registered_contrast_and_ci_rule():
    lt = _load("reviewer_revision.json")["e1_efficiency"]["lenses_minus_repeat_tok"]
    reg = _registry()
    assert round(lt["all_instances"]["mean_pp"], 2) == pytest.approx(
        float(reg["e1_lenses_vs_repeat_tok_delta_pp"]["value"]), abs=0.005
    )
    for src, row in lt["by_source"].items():
        enough = row["n_instances"] >= 8
        assert row["ci_reported"] is enough, src
        assert ("ci_low_pp" in row) is enough, src
