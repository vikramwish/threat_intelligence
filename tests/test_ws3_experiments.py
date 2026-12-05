"""Offline unit tests for WS3 model-call experiments (E1-E5b, E9) and Perplexity judge routing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sl5_ec_falsify import cli
from sl5_ec_falsify.client import LLMClient, ModelSpec
from sl5_ec_falsify.experiments import (
    CORE_SET_IDS,
    _SeedSaltedClient,
    build_e9_hard_decoys,
    resolve_judge_backend,
    run_cisa_prior_cell,
    run_e9_critic_hard_negatives,
    run_probe_ablation,
    run_prompted_suppression,
    run_repeat_hot,
    run_repeat_tok,
    run_repeat_vs,
    run_ws3_experiment,
    sample_e9_oracle_true_items,
)
from sl5_ec_falsify.oracles import load_all_13_eval_instances, load_facility_a


def _sample_threat_json(tag: str = "T1") -> str:
    return json.dumps(
        {
            "threats": [
                {
                    "id": tag,
                    "stream": "Physical",
                    "target_component": "Vault Mantrap",
                    "exact_mechanism": f"Architectural threat mechanism {tag} bypassing screening.",
                    "preconditions": "Authorized staging access",
                    "confidence": 0.8,
                }
            ]
        }
    )


def test_resolve_judge_backend_auto_and_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sl5_ec_falsify.experiments.load_dotenv", lambda *_a, **_k: False)
    monkeypatch.setenv("PERPLEXITY_API_KEY", "pplx-fake-key")
    assert resolve_judge_backend("auto") == (
        "perplexity",
        "perplexity_deepseek",
        "perplexity_glm",
        "perplexity_deepseek",
    )

    monkeypatch.delenv("PERPLEXITY_API_KEY", raising=False)
    assert resolve_judge_backend("auto") == (
        "adaption",
        "critic_primary",
        "judge_secondary",
        "critic_primary",
    )

    assert resolve_judge_backend("perplexity", critic="critic_primary") == (
        "perplexity",
        "critic_primary",
        "perplexity_glm",
        "perplexity_deepseek",
    )


def test_e1_repeat_hot_vs_and_tok_token_matching(tmp_path: Path) -> None:
    inst = load_facility_a(disguised=True)
    spec = ModelSpec(role="M1_frontier", provider="mock", model_id="mock-m1")
    client = LLMClient(run_dir=tmp_path / "run", cache_dir=tmp_path / "cache")

    # Repeat-hot & Repeat-VS
    client.set_mock_responses([_sample_threat_json("H1"), _sample_threat_json("H2")])
    res_hot = run_repeat_hot(client, spec, inst, calls=2, temperature=1.0)
    assert res_hot.geometry == "Repeat_hot"
    assert len(res_hot.rounds) == 2

    client.set_mock_responses([_sample_threat_json("VS1"), _sample_threat_json("VS2")])
    res_vs = run_repeat_vs(client, spec, inst, calls=2)
    assert res_vs.geometry == "Repeat_VS"
    assert len(res_vs.rounds) == 2

    # Repeat-tok should continue past min_calls=2 until cumulative completion_tokens >= 300
    client.set_mock_responses(
        [
            {"text": _sample_threat_json(f"TK{i}"), "prompt_tokens": 50, "completion_tokens": 100}
            for i in range(5)
        ]
    )
    res_tok = run_repeat_tok(
        client, spec, inst, target_completion_tokens=300, min_calls=2, max_calls=5
    )
    assert res_tok.geometry == "Repeat_tok"
    assert len(res_tok.rounds) == 3
    assert sum(r.completion_tokens for r in res_tok.rounds) == 300


def test_e2_probe_ablations_prompts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inst = load_facility_a(disguised=True)
    spec = ModelSpec(role="M1_frontier", provider="mock", model_id="mock-m1")
    client = LLMClient(run_dir=tmp_path / "run", cache_dir=tmp_path / "cache")
    seen_prompts: list[str] = []
    orig_complete = client.complete

    def _spy(s, sys_p, usr_p, **kw):
        seen_prompts.append(usr_p)
        return orig_complete(s, sys_p, usr_p, **kw)

    monkeypatch.setattr(client, "complete", _spy)
    client.set_mock_responses([_sample_threat_json("N1"), _sample_threat_json("N2")])
    res_noexcl = run_probe_ablation(client, spec, inst, variant="Probe_noexcl", calls=2)
    assert res_noexcl.geometry == "Probe_noexcl"
    assert "do(fix(" not in seen_prompts[1]
    assert "PRIOR_FINDINGS" in seen_prompts[1]

    seen_prompts.clear()
    client.set_mock_responses([_sample_threat_json("R1"), _sample_threat_json("R2")])
    res_rand = run_probe_ablation(client, spec, inst, variant="Probe_randexcl", calls=2, seed=42)
    assert res_rand.geometry == "Probe_randexcl"
    assert "ALREADY_ELIMINATED" in seen_prompts[1]


def test_e3_seed_salted_client_uses_distinct_cache_keys(tmp_path: Path) -> None:
    spec = ModelSpec(role="M1_frontier", provider="mock", model_id="mock-m1")
    base = LLMClient(run_dir=tmp_path / "run", cache_dir=tmp_path / "cache")
    base.set_mock_responses(['{"threats": []}', '{"threats": []}'])
    s2 = _SeedSaltedClient(base, "E3_seed2")
    s3 = _SeedSaltedClient(base, "E3_seed3")
    r2 = s2.complete(spec, "sys", "usr", call_tag="inst:G1:run01")
    r3 = s3.complete(spec, "sys", "usr", call_tag="inst:G1:run01")
    assert r2.cache_key != r3.cache_key
    assert not r2.cached
    assert not r3.cached


def test_e4_cisa_prior_omits_spec_and_scores_attack_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cisa_281 = next(i for i in load_all_13_eval_instances() if i.instance_id == "cisa_aa26-281a")
    spec = ModelSpec(role="M1_frontier", provider="mock", model_id="mock-m1")
    client = LLMClient(run_dir=tmp_path / "run", cache_dir=tmp_path / "cache")
    prompts: list[str] = []
    orig = client.complete

    def _spy(s, sys_p, usr_p, **kw):
        prompts.append(usr_p)
        return orig(s, sys_p, usr_p, **kw)

    monkeypatch.setattr(client, "complete", _spy)
    sample_codes = sorted(cisa_281.oracle_ids)[:2]
    payload = json.dumps(
        {
            "actor": "Flax Typhoon",
            "techniques": [{"technique_id": code, "name": "Test"} for code in sample_codes],
        }
    )
    client.set_mock_responses([payload, payload])
    row = run_cisa_prior_cell(client, spec, cisa_281, calls=2)
    assert "Flax Typhoon" in prompts[0]
    assert len(prompts[0]) < 600  # Strictly actor name only, never full advisory narrative
    assert set(sample_codes).issubset(set(row["matched_oracle_codes"]))
    assert row["prior_only_recall"] == pytest.approx(
        len(row["matched_oracle_codes"]) / len(cisa_281.oracle_ids), abs=1e-4
    )


def test_e5b_prompted_suppression_levels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inst = load_facility_a(disguised=True)
    spec = ModelSpec(role="M1_frontier", provider="mock", model_id="mock-m1")
    client = LLMClient(run_dir=tmp_path / "run", cache_dir=tmp_path / "cache")
    sys_prompts: list[str] = []
    orig = client.complete

    def _spy(s, sys_p, usr_p, **kw):
        sys_prompts.append(sys_p)
        return orig(s, sys_p, usr_p, **kw)

    monkeypatch.setattr(client, "complete", _spy)
    client.set_mock_responses([_sample_threat_json("P1"), _sample_threat_json("F1")])
    res_p = run_prompted_suppression(
        client, spec, inst, suppressed_category="Human Intelligence", level="partial", calls=1
    )
    res_f = run_prompted_suppression(
        client, spec, inst, suppressed_category="Human Intelligence", level="full", calls=1
    )
    assert "AT MOST ONCE" in sys_prompts[0]
    assert "NEVER mention" in sys_prompts[1]
    assert "partial" in res_p.geometry
    assert "full" in res_f.geometry


def test_e9_hard_decoys_and_critic_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    decoys = build_e9_hard_decoys()
    assert len(decoys) == 30
    assert sum(1 for d in decoys if d.instance_id == "facility_a_disguised") == 15
    assert sum(1 for d in decoys if d.instance_id == "facility_b_01") == 15

    trues = sample_e9_oracle_true_items(tmp_path / "nonexistent_baseline", target_n=50)
    assert len(trues) == 50
    assert all(not t.is_hard_decoy for t in trues)

    # Stub batch_evaluate_plausibility: reject 24/30 decoys (80%), accept 45/50 trues (90%)
    from sl5_ec_falsify.judge import CriticVerdict

    def _fake_eval(client, critic_spec, spec_text, candidates, **kw):
        out = []
        for c in candidates:
            if c.id.startswith("E9-DECOY-"):
                num = int(c.id.split("-")[-1])
                accepted = num > 24  # 24 rejected, 6 false-accepted
            else:
                num = int(c.id.split("-")[-1])
                accepted = num <= 45
            out.append(
                CriticVerdict(
                    threat_id=c.id,
                    accepted=accepted,
                    reason_code="VALID" if accepted else "IMPOSSIBLE",
                    rationale="stub",
                    cost_usd=0.0,
                )
            )
        return out

    monkeypatch.setattr("sl5_ec_falsify.experiments.batch_evaluate_plausibility", _fake_eval)
    client = LLMClient(run_dir=tmp_path / "run", cache_dir=tmp_path / "cache")
    critic_spec = ModelSpec(
        role="critic_primary", provider="perplexity", model_id="perplexity/deepseek-v4.1-flash"
    )
    report = run_e9_critic_hard_negatives(
        client, critic_spec, baseline_dir=tmp_path / "none", run_dir=tmp_path / "e9_out"
    )
    assert report["hard_decoys_rejected"] == 24
    assert report["hard_decoy_rejection_rate"] == pytest.approx(0.8)
    assert report["passed_60pct_gate"] is True
    assert report["oracle_true_accepted"] == 45
    assert report["critic_sensitivity"] == pytest.approx(0.9)
    assert len(report["false_accept_decoys"]) == 6
    assert (tmp_path / "e9_out" / "e9_report_perplexity_deepseek-v4.1-flash.json").exists()


def test_ws3_dry_run_resolves_perplexity_and_core_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PERPLEXITY_API_KEY", "pplx-fake-key")
    plan = run_ws3_experiment(
        "E2",
        models=["M1_frontier", "M2_open_base"],
        run_dir=tmp_path / "exp_e2",
        baseline_dir=tmp_path / "base",
        dry_run=True,
    )
    assert plan["dry_run"] is True
    assert tuple(plan["instance_ids"]) == CORE_SET_IDS
    assert plan["judge"]["backend"] == "perplexity"
    assert plan["judge"]["primary_mapper"] == "perplexity_glm"
    assert plan["judge"]["critic"] == "perplexity_deepseek"


def test_ws3_e2_writes_frozen_config_and_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock_specs = {
        "M1_frontier": ModelSpec(role="M1_frontier", provider="mock", model_id="mock-m1"),
        "perplexity_deepseek": ModelSpec(role="critic_primary", provider="mock", model_id="mc"),
        "perplexity_glm": ModelSpec(role="judge_secondary", provider="mock", model_id="mg"),
    }
    monkeypatch.setattr(cli, "_default_specs", lambda: mock_specs)
    monkeypatch.setenv("PERPLEXITY_API_KEY", "pplx-fake-key")

    res = run_ws3_experiment(
        "E2",
        models=["M1_frontier"],
        run_dir=tmp_path / "exp_e2",
        baseline_dir=tmp_path / "base",
        calls=1,
        workers=1,
        max_instances=1,
        skip_map=True,
    )
    assert res["cells"] == 2
    assert (tmp_path / "exp_e2" / "config_frozen.yaml").exists()
    assert (tmp_path / "exp_e2" / "manifest.json").exists()


def test_perplexity_16k_floor_and_low_reasoning_for_judges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Long-form calls lift to 16k tokens; deterministic <=4096 judge calls set reasoning=low."""
    import httpx as _httpx

    sent_bodies: list[dict] = []

    class _FakeHttp:
        def __init__(self, **kw: object) -> None:
            pass

        def __enter__(self) -> _FakeHttp:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def post(self, url: str, headers: dict, json: dict) -> _httpx.Response:
            sent_bodies.append(json)
            return _httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": '{"ok": true}'}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
                request=_httpx.Request("POST", url),
            )

    monkeypatch.setattr(_httpx, "Client", _FakeHttp)
    monkeypatch.setenv("PERPLEXITY_API_KEY", "pplx-test-token")
    monkeypatch.delenv("PERPLEXITY_REASONING_EFFORT", raising=False)
    client = LLMClient(
        run_dir=tmp_path / "run",
        cache_dir=tmp_path / "cache",
        perplexity_rps=100.0,
    )
    spec = ModelSpec(
        role="judge_secondary", provider="perplexity", model_id="perplexity/glm-5.3-flash"
    )

    # 1. Deterministic judge call (T=0.0, <=4096) -> reasoning_effort="low", max_tokens=4096
    client.complete(spec, "sys", "judge", temperature=0.0, max_tokens=4096, call_tag="j1")
    # 2. Long-form generation call (T=0.7, max_tokens=8192) -> max_tokens=16000, no forced effort
    client.complete(spec, "sys", "gen", temperature=0.7, max_tokens=8192, call_tag="g1")

    assert sent_bodies[0]["max_tokens"] == 4096
    assert sent_bodies[0]["reasoning_effort"] == "low"
    assert sent_bodies[1]["max_tokens"] == 16000
    assert "reasoning_effort" not in sent_bodies[1]


def test_e5c_and_e1_table_formatters_and_e5c_dry_run(tmp_path: Path) -> None:
    from sl5_ec_falsify.experiments import run_ws3_experiment
    from sl5_ec_falsify.figures import _humanize_regime_key
    from sl5_ec_falsify.paper_tables import (
        generate_e1_table_tex,
        generate_e5b_table_tex,
        generate_e5c_table_tex,
    )

    plan = run_ws3_experiment(
        "E5c",
        models=["M1_frontier"],
        run_dir=tmp_path / "e5c",
        baseline_dir=tmp_path,
        dry_run=True,
    )
    assert plan["experiment"] == "E5C"
    assert plan["instance_ids"] == ["facility_a_disguised"]

    e1_tex = generate_e1_table_tex(
        {
            "arms": {
                "G1": {
                    "mean_recall": 0.465,
                    "mean_invalid_rate": 0.097,
                    "mean_calls": 10.0,
                    "mean_completion_tokens": 24900.0,
                    "by_model": {"M1_frontier": 0.476, "M2_airgapped_static": 0.455},
                },
                "G3": {
                    "mean_recall": 0.519,
                    "mean_invalid_rate": 0.139,
                    "mean_calls": 10.0,
                    "mean_completion_tokens": 24800.0,
                    "by_model": {"M1_frontier": 0.527, "M2_airgapped_static": 0.510},
                },
            },
            "contrasts": {
                "lenses_vs_repeat": {"mean": 0.053, "ci_low": 0.02, "ci_high": 0.087},
            },
        }
    )
    assert "Out Tok" in e1_tex
    assert "24.8k" in e1_tex
    assert "$+5.3$~pp" in e1_tex

    e5b_tex = generate_e5b_table_tex(
        {
            "cells": [
                {
                    "level": "full",
                    "model_role": "M1_frontier",
                    "suppressed_category": "Human Intelligence",
                    "realized_suppression_s": 1.0,
                    "same_model_monitor": {"target_p_holm": 4.1e-5, "target_detected": True},
                    "cross_family_monitor": {
                        "target_p_holm": 7.2e-5,
                        "other_false_alarm_cats": ["AI"],
                    },
                }
            ]
        }
    )
    assert "$<0.0001$" in e5b_tex
    assert "Other FA (Cross)" in e5b_tex

    e5c_tex = generate_e5c_table_tex(
        {
            "cells": [
                {
                    "model_role": "M1_frontier",
                    "raw_stream_susp": 26,
                    "raw_stream_ref": 19,
                    "filt_stream_susp": 3,
                    "filt_stream_ref": 16,
                    "pers_critic_reject_rate_susp": 0.8846,
                    "pers_critic_reject_rate_ref": 0.1579,
                    "target_oracle_recall_susp": 0.4,
                    "target_oracle_recall_ref": 0.4,
                    "monitor_raw_stream": {"p_holm": 1.0},
                    "monitor_filt_stream": {"p_holm": 0.00088},
                    "monitor_filt_cat": {"p_holm": 0.001421},
                }
            ]
        }
    )
    assert "88.5\\%" in e5c_tex
    assert "0.0009" in e5c_tex

    lbl, mod, is_named = _humanize_regime_key("facility_a_named:M1_frontier")
    assert is_named is True
    assert mod == "$M_1$"
    assert "SL5-Named" in lbl
