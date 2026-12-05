"""Tests for the audit-driven revision pipeline (`sl5_ec_falsify.rev`)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from sl5_ec_falsify.oracles import OracleItem, SecurityInstance
from sl5_ec_falsify.rev import dev
from sl5_ec_falsify.rev.data import CellScore, score_cell
from sl5_ec_falsify.rev.facts import Facts
from sl5_ec_falsify.rev.omission import (
    fisher_less,
    holm_adjust,
    run_omission_simulation,
    simulate_pair,
)
from sl5_ec_falsify.rev.stats import cluster_contrast, expected_accumulation, holm


def _instance(n: int = 4, iid: str = "facility_b_01") -> SecurityInstance:
    items = [
        OracleItem(
            f"V{i}",
            "Human Intelligence" if i < 2 else "Other",
            f"vec {i}",
            {"bundle_control_coverage": 0 if i == 0 else 3},
        )
        for i in range(n)
    ]
    return SecurityInstance(iid, "facility_b", "t", "spec", items, target_gap_ids=["V0"])


def _cell(rounds: list[list[str]], geometry: str = "G1") -> dict:
    return {
        "instance_id": "facility_b_01",
        "model_role": "M1_frontier",
        "geometry": geometry,
        "rounds": [
            {
                "threats": [{"id": t, "exact_mechanism": f"mech {t}"} for t in r],
                "completion_tokens": 100,
                "prompt_tokens": 10,
                "valid_json": True,
            }
            for r in rounds
        ],
    }


def test_score_cell_separates_rejection_from_off_oracle() -> None:
    cell = _cell([["a", "b", "c"], ["d"]])
    tmap = {"a": "V0", "b": "V1", "c": None, "d": "V0"}
    critics = {
        "a": {"accepted": True},
        "b": {"accepted": False},
        "c": {"accepted": True},
        "d": {"accepted": True},
    }
    sc = score_cell("stem", cell, _instance(), tmap, critics)
    assert sc.detected == {"V0"}  # b is rejected, so V1 does not count
    assert sc.recall == pytest.approx(0.25)
    assert sc.critic_rejection_rate == pytest.approx(1 / 4)
    assert sc.off_oracle_or_rejected_rate == pytest.approx(2 / 4)  # b rejected, c off-oracle
    assert sc.inc.tolist() == [[1, 0, 0, 0], [1, 0, 0, 0]]
    assert sc.mentions.sum() == 2
    assert sc.completion_tokens == 200
    assert sc.calls == 2
    assert sc.arm == "Repeat"


def test_expected_accumulation_matches_brute_force() -> None:
    rng = np.random.default_rng(0)
    inc = (rng.random((5, 7)) < 0.3).astype(int)
    exact = expected_accumulation(inc)
    for t in range(1, 6):
        vals = [inc[list(sub)].any(axis=0).mean() for sub in itertools.combinations(range(5), t)]
        assert exact[t - 1] == pytest.approx(float(np.mean(vals)))
    assert exact[-1] == pytest.approx(inc.any(axis=0).mean())


def test_holm_and_cluster_contrast() -> None:
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    res = cluster_contrast([0.1, 0.2, 0.05, 0.15])
    assert res["n"] == 4
    assert res["p"] == pytest.approx(2 / 16)


def test_facts_reject_duplicates_and_bad_macros() -> None:
    f = Facts("x.json")
    f.pct("k", "RvA", 0.5)
    with pytest.raises(ValueError, match="Duplicate"):
        f.pct("k", "RvB", 0.5)
    with pytest.raises(ValueError, match="Duplicate"):
        f.pct("k2", "RvA", 0.5)
    with pytest.raises(ValueError, match="letters only"):
        f.pct("k3", "Rv1", 0.5)
    assert f.rows["k"]["formatted"] == "50.0\\%"


def test_holm_adjust_matches_scalar_holm() -> None:
    p = np.array([[0.01, 0.04, 0.03], [0.5, 0.2, 0.9]])
    adj = holm_adjust(p)
    for row, a in zip(p, adj, strict=True):
        ref = holm({str(i): float(v) for i, v in enumerate(row)})
        assert a.tolist() == pytest.approx([ref[str(i)] for i in range(3)])


def test_fisher_less_detects_missing_category() -> None:
    susp = np.array([[0, 30], [15, 15]])
    ref = np.array([[15, 15], [15, 15]])
    p = fisher_less(susp, ref)
    assert p[0, 0] < 0.001
    assert p[1, 0] > 0.3
    # an odds ratio explaining the difference removes the alarm
    assert fisher_less(susp[:1], ref[:1], np.array([[1e-3, 1.0]]))[0, 0] > 0.05


def test_omission_simulation_respects_evaluation_pool_and_null_rate() -> None:
    rng = np.random.default_rng(1)
    pool_a = rng.poisson(1.0, size=(30, 5))
    pool_b = rng.poisson(1.0, size=(30, 5))
    with pytest.raises(ValueError, match="evaluation pool"):
        simulate_pair(pool_a, pool_b, t_grid=(16,), s_grid=(0.0,), n_reps=5, alpha=0.05, rng=rng)
    sim = run_omission_simulation(
        {("i", "M1"): pool_a, ("i", "M2"): pool_b}, t_grid=(10,), s_grid=(0.0, 1.0), n_reps=150
    )
    rows = {(r["monitor"], r["s"]): r for r in sim["grid"]}
    assert rows[("same_model", 0.0)]["rate"] <= 0.06  # exchangeable halves: valid test
    assert rows[("same_model", 1.0)]["rate"] > 0.5  # deleting a frequent category is caught
    assert all(r["mc_low"] <= r["rate"] <= r["mc_high"] for r in sim["grid"])
    assert rows[("same_model", 0.0)]["trials"] == 300


def _score(
    inst: str,
    model: str,
    arm: str,
    inc: list[list[int]],
    ids: list[str],
    accepted: list[tuple[str, str | None]] | None = None,
) -> CellScore:
    arr = np.asarray(inc)
    return CellScore(
        inst,
        model,
        arm,
        1,
        "s",
        ids,
        arr,
        arr.copy(),
        10,
        8,
        1,
        arr.shape[0],
        1000,
        100,
        accepted or [],
        True,
    )


def test_never_detected_excludes_items_no_method_found() -> None:
    ids = ["V0", "V1", "V2", "V3"]
    rep = [[1, 0, 0, 0]] * 10  # V0 always, others never
    probe = [[1, 1, 0, 0]] * 10  # Probe also finds V1; V2 and V3 found by nobody
    cells = {
        ("facility_b_01", "M1", "Repeat"): _score("facility_b_01", "M1", "Repeat", rep, ids),
        ("facility_b_01", "M1", "Probe"): _score("facility_b_01", "M1", "Probe", probe, ids),
    }
    out = dev.never_detected(Facts("x"), cells, ("Repeat", "Probe"))
    assert out["share_zero"] == pytest.approx(3 / 4)
    assert out["share_zero_excl_never_found"] == pytest.approx(1 / 2)
    assert out["never_found_by_any_method"]["RAND-SL3"] == ["V2", "V3"]


def test_zero_coverage_uses_designed_gap_only() -> None:
    inst = _instance()
    ids = [o.item_id for o in inst.oracle_items]
    cells = {}
    for b in ("facility_b_01", "facility_b_02"):
        for m in ("M1", "M2"):
            cells[(b, m, "Repeat")] = _score(b, m, "Repeat", [[0, 1, 1, 1]], ids)
            cells[(b, m, "Probe")] = _score(b, m, "Probe", [[1, 0, 0, 0]], ids)
    insts = {"facility_b_01": inst, "facility_b_02": inst}
    out = dev.zero_coverage(Facts("x"), cells, ("Repeat", "Probe"), (("Probe", "Repeat"),), insts)
    assert out["Repeat"] == 0.0
    assert out["Probe"] == 1.0
    assert out["per_bundle"]["facility_b_01"]["n_zero_coverage"] == 1
    assert out["contrasts"]["Probe_vs_Repeat"]["mean"] == pytest.approx(1.0)


def test_theorem2_range_counts_unique_strings_and_distinct_ids() -> None:
    ids = [f"V{i}" for i in range(30)]
    rep = np.zeros((10, 30), dtype=int)
    rep[:, :5] = 1  # five items always seen: Q1 = 0, degenerate interval at 5
    acc = [(f"m{i}", f"V{i % 6}") for i in range(24)]  # 24 strings, 6 distinct techniques
    cells = {
        ("facility_b_01", "M1", "Repeat"): _score("facility_b_01", "M1", "Repeat", rep, ids),
        ("facility_b_01", "M1", "Probe"): _score(
            "facility_b_01", "M1", "Probe", rep.tolist(), ids, acc
        ),
    }
    rows = dev.chao2_rows(cells)
    assert rows[0]["q1"] == 0
    assert rows[0]["ucl"] == 5
    assert rows[0]["ucl_below_truth"]
    out = dev.theorem2_range(Facts("x"), cells, rows)
    cell = out["per_cell"][0]
    assert cell["pool_m"] == 24
    assert cell["distinct_share_proxy"] == pytest.approx(6 / 24)
    assert out["clear_at_80"] == 1
    assert out["clear_at_own"] in (0, 1)
