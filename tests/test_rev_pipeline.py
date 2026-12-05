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


def test_neutral_lenses_share_no_vocabulary_with_ground_truth() -> None:
    import csv

    from sl5_ec_falsify.oracles import ROOT, check_forbidden_terms
    from sl5_ec_falsify.rev.pipeline import NEUTRAL_LENSES, content_words

    rows = list(csv.DictReader((ROOT / "data" / "raw" / "rand_38_vectors.csv").open()))
    vocab = content_words(" ".join(f"{r['category']} {r['short_name']}" for r in rows))
    assert len(NEUTRAL_LENSES) == 5
    for _, text in NEUTRAL_LENSES:
        assert content_words(text) & vocab == set()
        assert check_forbidden_terms(text) == []


def test_critic_prompt_uses_neutral_ids_and_hides_labels() -> None:
    from sl5_ec_falsify.rev.pipeline import critic_prompt

    batch = [
        {
            "id": "E9-DECOY-01",
            "stream": "Network",
            "target_component": "Portal",
            "exact_mechanism": "Hijack the portal",
            "preconditions": "Access to the portal",
        }
    ]
    prompt = critic_prompt("SPEC", batch, ["[Network] X: y"], cti=False)
    assert "ID: C01" in prompt
    assert "DECOY" not in prompt
    assert "source_lens" not in prompt
    assert "1. [Network] X: y" in prompt


def test_mapper_catalog_names_attack_techniques() -> None:
    from sl5_ec_falsify.rev.pipeline import catalog_text

    inst = SecurityInstance(
        "cisa_x",
        "cisa_post_cutoff",
        "t",
        "spec",
        [
            OracleItem(
                "T1190",
                "MITRE_ATTACK_PARENT",
                "T1190",
                {"technique_name": "Exploit Public-Facing Application"},
            )
        ],
    )
    assert "T1190 [MITRE_ATTACK_PARENT]: Exploit Public-Facing Application" in catalog_text(inst)


def test_judge_cell_separates_validity_from_duplication(tmp_path) -> None:
    from sl5_ec_falsify.client import LLMClient, ModelSpec
    from sl5_ec_falsify.rev.pipeline import Judge

    client = LLMClient(run_dir=tmp_path / "run", cache_dir=tmp_path / "cache")
    critic = ModelSpec(role="critic_primary", provider="mock", model_id="mock-critic")
    mapper = ModelSpec(role="judge_secondary", provider="mock", model_id="mock-mapper")
    client.set_mock_responses(
        [
            '{"verdicts": [{"id": "C01", "validity": "VALID", "duplicate": false},'
            ' {"id": "C02", "validity": "IMPOSSIBLE", "duplicate": false}]}',
            '{"verdicts": [{"id": "C01", "validity": "VALID", "duplicate": true}]}',
            '{"mappings": [{"id": "M01", "matched_id": "V0"}, {"id": "M02", "matched_id": "V0"}]}',
        ]
    )
    cell = _cell([["a", "b"], ["c"]])
    for i, rnd in enumerate(cell["rounds"], start=1):
        rnd["round_idx"] = i
    verdicts, mappings = Judge(client, critic, mapper).judge_cell(_instance(), cell, "t")
    assert verdicts["a"] == {"accepted": True, "reason_code": "VALID", "duplicate": False}
    assert verdicts["b"]["accepted"] is False
    assert verdicts["c"]["accepted"] is True  # a duplicate of a valid threat is still valid
    assert verdicts["c"]["duplicate"] is True
    assert mappings == {"a": {"primary": "V0"}, "c": {"primary": "V0"}}
    sc = score_cell(
        "s", cell, _instance(), {k: v["primary"] for k, v in mappings.items()}, verdicts
    )
    assert sc.inc.tolist() == [[1, 0, 0, 0], [1, 0, 0, 0]]


def test_cisa_clean_redaction_leaves_no_marker() -> None:
    import yaml

    from sl5_ec_falsify.oracles import CONFIG_PATH, parse_cisa_advisory

    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    entry = next(e for e in cfg["cisa_corpus"] if e["id"] == "aa26-281a")
    legacy = parse_cisa_advisory(entry)
    clean = parse_cisa_advisory(entry, clean_redaction=True)
    assert "[TECHNIQUE_REDACTED]" in legacy.spec_text
    assert "REDACTED" not in clean.spec_text
    assert "[\n]" not in clean.spec_text
    assert [o.item_id for o in legacy.oracle_items] == [o.item_id for o in clean.oracle_items]
    assert all(o.metadata["technique_name"] for o in clean.oracle_items)


def test_thompson_policy_prefers_rewarding_arms_and_is_seeded() -> None:
    from sl5_ec_falsify.rev.adaptive import FRAMES, ThompsonPolicy, session_seed

    a, b = ThompsonPolicy(7), ThompsonPolicy(7)
    assert [a.choose() for _ in range(5)] == [b.choose() for _ in range(5)]
    assert session_seed("x", 1) != session_seed("y", 1)
    pol = ThompsonPolicy(3)
    for _ in range(30):
        for f in FRAMES:
            pol.update(f, "M1" if f == "probe" else "M2", 9.0 if f == "probe" else 0.0)
    picks = [pol.choose() for _ in range(50)]
    assert sum(f == "probe" for f, _ in picks) >= 45
    assert sum(m == "M1" for _, m in picks) >= 45


def test_adaptive_session_reward_is_oracle_free(tmp_path) -> None:
    from sl5_ec_falsify.client import LLMClient, ModelSpec
    from sl5_ec_falsify.rev.adaptive import run_adaptive_session
    from sl5_ec_falsify.rev.pipeline import Judge

    client = LLMClient(run_dir=tmp_path / "run", cache_dir=tmp_path / "cache")
    gen = {m: ModelSpec(role=f"{m}_x", provider="mock", model_id=f"mock-{m}") for m in ("M1", "M2")}
    judge = Judge(
        client,
        ModelSpec(role="critic_primary", provider="mock", model_id="c"),
        ModelSpec(role="judge_secondary", provider="mock", model_id="m"),
    )
    threat = (
        '{"threats": [{"stream": "Network", "target_component": "Portal", '
        '"exact_mechanism": "Hijack %d", "preconditions": "x"}]}'
    )
    client.set_mock_responses(
        [
            threat % 1,
            '{"verdicts": [{"id": "C01", "validity": "VALID", "duplicate": false}]}',
            threat % 2,
            '{"verdicts": [{"id": "C01", "validity": "VALID", "duplicate": true}]}',
        ]
    )
    cell, verdicts = run_adaptive_session(client, judge, gen, _instance(), calls=2, seed=1)
    trace = cell["policy"]["trace"]
    assert [t["reward"] for t in trace] == [1, 0]  # the duplicate earns nothing
    assert cell["policy"]["distinct_accepted"] == 1
    assert len(verdicts) == 2
    assert cell["model_role"] == "M1+M2"
    assert all(r["model"] in ("M1", "M2") for r in cell["rounds"])
