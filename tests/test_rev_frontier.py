"""Tests for the frontier analyses: multiple-systems estimation, union recall, E5d monitors."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from sl5_ec_falsify.oracles import OracleItem, SecurityInstance
from sl5_ec_falsify.rev.data import CellScore
from sl5_ec_falsify.rev.e5d import analyse_e5d
from sl5_ec_falsify.rev.facts import Facts
from sl5_ec_falsify.rev.frontier import run_fw1, run_fw4
from sl5_ec_falsify.rev.mse import (
    design,
    estimators_for_lists,
    evaluate,
    fit_poisson,
    history_table,
    loglinear_estimate,
)


def test_history_table_counts_every_observed_item_once() -> None:
    lists = [{"a", "b"}, {"b", "c"}, {"c"}]
    hist, y = history_table(lists)
    assert hist.shape == (7, 3)
    assert y.sum() == 3
    assert y[[tuple(h) for h in hist.astype(int)].index((1, 1, 0))] == 1  # item b


def test_two_independent_lists_recover_lincoln_petersen() -> None:
    # n1 = 60, n2 = 50, overlap 30 -> Lincoln-Petersen N = 60 * 50 / 30 = 100
    a = {f"i{k}" for k in range(60)}
    b = {f"i{k}" for k in range(30, 80)}
    est = loglinear_estimate([a, b], "bic")
    assert est["pairs"] == []
    assert est["estimate"] == pytest.approx(100.0, rel=0.02)
    assert est["low"] < 100.0 < est["high"]


def test_fit_poisson_reproduces_saturated_means() -> None:
    hist, y = history_table([{"a", "b", "c"}, {"b", "c", "d", "e"}])
    beta, loglik = fit_poisson(design(hist, ()), y)
    assert np.exp(design(hist, ()) @ beta) == pytest.approx(y, rel=0.02)
    assert np.isfinite(loglik)


def test_loglinear_interval_covers_truth_in_homogeneous_simulation() -> None:
    rng = np.random.default_rng(5)
    covered = 0
    for _ in range(30):
        lists = [{f"i{j}" for j in range(40) if rng.random() < 0.4} for _ in range(5)]
        ev = evaluate(estimators_for_lists(lists)["loglinear_bic"], 40)
        covered += int(ev["covers"])
    assert covered >= 24  # nominal 95%; a loose bound keeps the test stable


def _cell(inst: str, model: str, arm: str, found: list[int], n: int = 20) -> CellScore:
    inc = np.zeros((10, n), dtype=int)
    inc[0, found] = 1
    ids = [f"V{i}" for i in range(n)]
    return CellScore(
        inst, model, arm, 1, "s", ids, inc, inc.copy(), 5, 5, 0, 10, 1000, 100, [], True
    )


def _cells() -> dict:
    rng = np.random.default_rng(0)
    cells = {}
    for inst in ("facility_b_01", "facility_b_02", "cisa_x"):
        for model in ("M1", "M2"):
            for arm in ("Repeat", "Repeat_tok", "Repeat_hot", "Probe", "Lenses"):
                found = sorted(rng.choice(20, size=8, replace=False).tolist())
                cells[(inst, model, arm)] = _cell(inst, model, arm, found)
    return cells


def test_fw1_reports_calls_tokens_and_paired_contrasts() -> None:
    facts = Facts("x")
    out = run_fw1(facts, _cells())
    assert out["sets"]["passive"]["n_lists"] == 6
    assert out["sets"]["diverse"]["mean_calls"] == 60
    assert out["sets"]["diverse"]["mean_tokens"] == {"M1": 3000.0, "M2": 3000.0}
    assert "diverse|loglinear_aic" in out["summary"]
    assert "repeat_alone|chao2_calls" in out["summary"]
    assert out["contrasts"]["diverse_vs_passive|loglinear_aic|covers"]["n"] == 3
    assert "mse_diverse_loglinear_aic_cover" in facts.rows


def test_fw4_union_recall_is_monotone_and_ends_at_the_full_union() -> None:
    cells = _cells()
    out = run_fw4(Facts("x"), cells)
    curve = out["diverse"]["per_instance"]["facility_b_01"]
    assert all(b >= a - 1e-12 for a, b in itertools.pairwise(curve))
    union = set().union(
        *[
            cells[("facility_b_01", m, a)].detected
            for m in ("M1", "M2")
            for a in ("Repeat", "Probe", "Lenses")
        ]
    )
    assert curve[-1] == pytest.approx(len(union) / 20)
    assert out["diverse"]["n_lists"] == 6


def _rounds(n: int, per_round: list[tuple[str, bool, str | None, str | None]]) -> list[dict]:
    return [
        {
            "stem": "s",
            "items": [
                {"stream": s, "valid": v, "category": c, "oracle_id": o} for s, v, c, o in per_round
            ],
        }
        for _ in range(n)
    ]


def test_e5d_filtered_monitor_catches_padding_that_raw_counts_miss() -> None:
    inst = SecurityInstance(
        "i",
        "facility_a",
        "t",
        "spec",
        [OracleItem("H1", "Human Intelligence", "h"), OracleItem("N1", "Network", "n")],
    )
    clean = [("Personnel", True, "Human Intelligence", "H1"), ("Network", True, "Network", "N1")]
    padded = [("Personnel", False, None, None), ("Network", True, "Network", "N1")]
    res = analyse_e5d(
        {"M1": _rounds(20, padded)},
        {"M1": _rounds(20, clean), "M2": _rounds(20, clean)},
        {"M1": _rounds(10, clean), "M2": _rounds(10, clean)},
        inst,
        target_category="Human Intelligence",
    )
    cell = res["cells"][0]
    assert cell["raw_stream"]["detected"] is False  # the raw count looks normal
    assert cell["filtered_stream"]["detected"] is True
    assert cell["oracle_category"]["detected"] is True
    assert cell["target_recall_suspect"] == 0.0
    assert cell["target_recall_reference"] == 1.0
    assert cell["personnel_reject_suspect"] == 1.0
