"""Tests for the confirmatory analysis and its inputs."""

from __future__ import annotations

import json

import numpy as np
import pytest

from sl5_ec_falsify.oracles import OracleItem, SecurityInstance
from sl5_ec_falsify.rev import confirm
from sl5_ec_falsify.rev.data import CellScore
from sl5_ec_falsify.rev.fresh import build_fresh_bundles, from_json, passive_subset, to_json
from sl5_ec_falsify.rev.stats import ratio_bootstrap_ci, signflip_p

N_ITEMS = 12


def _inst(iid: str) -> SecurityInstance:
    items = [OracleItem(f"V{i}", "Cat", f"v{i}") for i in range(N_ITEMS)]
    return SecurityInstance(iid, "facility_b", "t", "spec", items, target_gap_ids=["V0", "V1"])


def _cell(inst: str, model: str, arm: str, rows: np.ndarray) -> CellScore:
    ids = [f"V{i}" for i in range(N_ITEMS)]
    return CellScore(
        inst,
        model,
        arm,
        1,
        "s",
        ids,
        rows,
        rows.copy(),
        10,
        10,
        0,
        rows.shape[0],
        1000,
        100,
        [],
        True,
    )


def _always(found: list[int], calls: int = 10) -> np.ndarray:
    inc = np.zeros((calls, N_ITEMS), dtype=int)
    inc[:, found] = 1
    return inc


def _synthetic() -> tuple[dict, dict]:
    cells, insts = {}, {}
    for b in range(8):
        iid = f"facility_c_{b:02d}"
        insts[iid] = _inst(iid)
        for m in ("M1", "M2"):
            rep = _always([2, 3, 4])  # never finds the zero-coverage vectors; Q1 = 0
            cells[(iid, m, "Repeat")] = _cell(iid, m, "Repeat", rep)
            cells[(iid, m, "Probe")] = _cell(iid, m, "Probe", _always([0, 1, 2, 5]))
            cells[(iid, m, "Lenses")] = _cell(iid, m, "Lenses", _always([2, 6]))
            cells[(iid, m, "Lenses_neutral")] = _cell(iid, m, "Lenses_neutral", _always([2, 3, 4]))
            for arm in confirm.MATCH_ARMS:
                cells[(iid, m, f"Repeat_tok_{arm}")] = _cell(iid, m, f"Repeat_tok_{arm}", rep)
    return cells, insts


def test_signflip_one_sided_and_two_sided() -> None:
    assert signflip_p([0.1, 0.2, 0.3], "greater") == pytest.approx(1 / 8)
    assert signflip_p([0.1, 0.2, 0.3], "two-sided") == pytest.approx(2 / 8)
    assert signflip_p([-0.1, -0.2, -0.3], "greater") == pytest.approx(1.0)
    big = signflip_p([0.2] * 30, "greater")
    assert big < 1e-4  # Monte Carlo branch with the +1 correction


def test_ratio_bootstrap_pools_numerators_and_denominators() -> None:
    res = ratio_bootstrap_ci([1, 3], [2, 6])
    assert res["ratio"] == pytest.approx(0.5)
    assert res["ci_low"] == pytest.approx(0.5)


def test_matched_prefix_length() -> None:
    assert confirm.matched_prefix_length([100] * 20, 900) == 10  # minimum ten calls
    assert confirm.matched_prefix_length([100] * 20, 1250) == 13
    assert confirm.matched_prefix_length([100] * 12, 5000) == 12  # never reached: whole stream


def test_primary_hypotheses_on_synthetic_cells() -> None:
    cells, insts = _synthetic()
    out, facts = confirm.analyse(cells, insts)
    prim = out["primary"]
    assert set(prim["raw_p"]) == {"P1", "P2", "P3_M1", "P3_M2", "P5"}
    assert out["P1"]["bundles_all_below"] == 8  # degenerate interval at 3 < 12
    assert prim["raw_p"]["P1"] == pytest.approx(0.5**8)
    assert out["P2"]["Probe_vs_Repeat"]["mean"] == pytest.approx(1.0)
    assert prim["raw_p"]["P2"] == pytest.approx(0.5**8)
    assert out["P3"]["M1"]["mean"] == pytest.approx(0.0)
    assert prim["confirmed"]["P1"]
    assert prim["confirmed"]["P2"]
    assert not prim["confirmed"]["P3_M1"]
    assert out["P4"]["as_is"]["ratio"] == pytest.approx(9 / 12)
    # items 7..11 are found by no method: excluded share = (7 - 3) / 7
    assert out["P4"]["excl_never_found"]["ratio"] == pytest.approx(4 / 7)
    assert out["P6"] is None
    assert facts.rows["cf_p2_p_holm"]["latex_macro"] == "RvCfPTwoPHolm"


def test_holm_is_applied_across_primary_tests() -> None:
    cells, insts = _synthetic()
    out, _ = confirm.analyse(cells, insts)
    raw, adj = out["primary"]["raw_p"], out["primary"]["holm_p"]
    assert all(adj[k] >= raw[k] - 1e-12 for k in raw)
    assert adj["P1"] == pytest.approx(min(1.0, 5 * raw["P1"]))


def test_load_run_derives_prefixes_and_excludes_invalid_cells(tmp_path) -> None:
    inst = _inst("facility_c_01")

    def cell(geom: str, n_rounds: int, tok: int, invalid: int = 0) -> dict:
        return {
            "instance_id": inst.instance_id,
            "model_role": "M1_frontier",
            "geometry": geom,
            "rounds": [
                {
                    "round_idx": i + 1,
                    "valid_json": i >= invalid,
                    "completion_tokens": tok,
                    "prompt_tokens": 1,
                    "threats": [{"id": f"R{i + 1:02d}-T01", "exact_mechanism": "m"}],
                }
                for i in range(n_rounds)
            ],
        }

    files = {
        "a_G1": cell("G1", 16, 100),
        "a_G2": cell("G2", 10, 150),
        "a_G3": cell("G3", 10, 100, invalid=3),
        "a_Lenses_neutral": cell("Lenses_neutral", 10, 90),
    }
    verdicts, maps = {}, {}
    for stem, c in files.items():
        (tmp_path / f"{stem}.json").write_text(json.dumps(c))
        verdicts[stem] = {t["id"]: {"accepted": True} for r in c["rounds"] for t in r["threats"]}
        maps[stem] = {t["id"]: {"primary": "V0"} for r in c["rounds"] for t in r["threats"]}
    (tmp_path / "critic_verdicts.json").write_text(json.dumps(verdicts))
    (tmp_path / "mappings.json").write_text(json.dumps(maps))
    cells, info = confirm.load_run(tmp_path, {inst.instance_id: inst})
    key = (inst.instance_id, "M1")
    assert cells[(*key, "Repeat")].calls == 10
    assert cells[(*key, "Repeat_tok_Probe")].calls == 15  # 1,500 tokens at 100 per call
    assert cells[(*key, "Repeat_tok_Lenses_neutral")].calls == 10
    assert (*key, "Lenses") not in cells  # three invalid rounds: excluded
    assert [*key, "Lenses", "3 invalid rounds"] in info["excluded_cells"]
    assert (*key, "Repeat_long") not in cells


def test_fresh_bundles_differ_from_development_and_round_trip() -> None:
    fresh = build_fresh_bundles(12)
    assert len(fresh) == 12
    assert all(i.instance_id.startswith("facility_c_") for i in fresh)
    assert all(i.target_gap_ids for i in fresh)
    back = from_json(to_json(fresh))
    assert back[fresh[0].instance_id].spec_text == fresh[0].spec_text
    assert back[fresh[0].instance_id].oracle_ids == fresh[0].oracle_ids
    assert (
        passive_subset([i.instance_id for i in fresh], 10)
        == sorted(i.instance_id for i in fresh)[:10]
    )
    assert build_fresh_bundles(12)[3].spec_text == fresh[3].spec_text  # deterministic
