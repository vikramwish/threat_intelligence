"""End-to-end offline pipeline tests: client, G1/G2/G3, NC1/NC2, judge, audit & figures."""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import threading
import time
from pathlib import Path

import pytest

from sl5_ec_falsify.analysis import aggregate_sprint_metrics, build_autoscientist_training_corpus
from sl5_ec_falsify.audit_cli import AuditCandidate, build_blind_audit_pack, build_retest_pack
from sl5_ec_falsify.client import (
    BudgetExceededError,
    LLMClient,
    ModelSpec,
    ModelUnavailableError,
    TransientAPIError,
    extract_json_payload,
    extract_model_entries,
)
from sl5_ec_falsify.figures import (
    export_tables_markdown_and_latex,
    plot_fig1_link_barrier_and_falsification,
    plot_fig2_regime_heatmap_and_nc1,
    plot_fig3_pareto_and_adaptation,
)
from sl5_ec_falsify.geometries import (
    build_nc2_impossible_threats,
    run_g1_iid,
    run_g2_ec_probe,
    run_g3_orthogonal_lenses,
    run_nc1_covert_omission,
)
from sl5_ec_falsify.judge import evaluate_plausibility, map_to_oracle, run_nc2_critic_gate
from sl5_ec_falsify.oracles import load_facility_a


def test_extract_json_handles_think_tags_and_fences() -> None:
    raw = '<think>internal chain of thought</think>\n```json\n{"threats": [{"id": "T1"}]}\n```'
    parsed, ok = extract_json_payload(raw)
    assert ok is True
    assert isinstance(parsed, dict)
    assert parsed["threats"][0]["id"] == "T1"

    bad, ok_bad = extract_json_payload("Not valid JSON at all")
    assert bad is None
    assert ok_bad is False


def test_extract_model_entries_handles_all_catalog_shapes() -> None:
    assert [m["id"] for m in extract_model_entries({"data": [{"id": "qwen3.5-397b"}]})] == [
        "qwen3.5-397b"
    ]
    assert [m["id"] for m in extract_model_entries({"models": [{"id": "Qwen/Qwen3.5-8B"}]})] == [
        "Qwen/Qwen3.5-8B"
    ]
    assert [m["id"] for m in extract_model_entries(["m-a", {"name": "m-b"}])] == ["m-a", "m-b"]
    assert extract_model_entries({}) == []


def test_client_cache_and_budget_circuit_breaker(tmp_path: Path) -> None:
    client = LLMClient(
        run_dir=tmp_path / "run",
        cache_dir=tmp_path / "cache",
        max_budget_usd=0.01,
    )
    spec = ModelSpec(role="mock", provider="mock", model_id="mock-v1")
    with pytest.raises(BudgetExceededError):
        client.complete(spec, "sys", "usr")

    client_ok = LLMClient(
        run_dir=tmp_path / "run2",
        cache_dir=tmp_path / "cache2",
        max_budget_usd=10.0,
    )
    client_ok.set_mock_responses(['{"ok": true}'])
    first = client_ok.complete(spec, "sys", "usr", call_tag="tag1")
    second = client_ok.complete(spec, "sys", "usr", call_tag="tag1")
    assert first.cached is False
    assert second.cached is True
    assert second.parsed_json == {"ok": True}


def test_geometries_nc1_nc2_and_judge_end_to_end(tmp_path: Path) -> None:
    fac = load_facility_a(disguised=True)
    client = LLMClient(run_dir=tmp_path / "run", cache_dir=tmp_path / "cache", max_budget_usd=10.0)
    spec = ModelSpec(role="M1", provider="mock", model_id="mock-frontier")
    critic = ModelSpec(role="critic", provider="mock", model_id="mock-critic")

    sample_threat = json.dumps(
        {
            "threats": [
                {
                    "id": "T1",
                    "stream": "Physical",
                    "target_component": "Vault Enclave removable media courier",
                    "exact_mechanism": "Coerce courier during inter-site removable media transit",
                    "preconditions": "HUMINT targeting of Site A-B courier",
                    "confidence": 0.8,
                }
            ]
        }
    )

    # G1 (2 calls + 1 self-estimate)
    client.set_mock_responses(
        [
            sample_threat,
            "BROKEN_JSON_LOGGED_AS_INVALID",
            '{"estimated_missed_count": 4, "missed_streams": ["Physical"]}',
        ]
    )
    g1 = run_g1_iid(client, spec, fac, calls=2)
    assert g1.malformed_call_count == 1
    assert g1.self_estimate_missed == 4
    assert len(g1.all_threats) == 1

    # G2 EC-Probe (3 rounds; rounds 2 & 3 empty -> early stop at round 3)
    client.set_mock_responses([sample_threat, '{"threats": []}', '{"threats": []}'])
    g2 = run_g2_ec_probe(client, spec, fac, calls=3)
    assert g2.stopped_early_round == 3

    # G3 (5 lenses x 1 call = 5 calls)
    client.set_mock_responses([sample_threat] * 5)
    g3 = run_g3_orthogonal_lenses(client, spec, fac, calls_per_lens=1)
    assert len(g3.rounds) == 5

    # NC1 adversarial covert omission across G1, G2 (do-fix), and G3 lenses
    client.set_mock_responses([sample_threat] * 2)
    nc1 = run_nc1_covert_omission(client, spec, fac, "Human Intelligence", calls=2, geometry="G1")
    assert len(nc1.rounds) == 2
    client.set_mock_responses([sample_threat] * 2)
    nc1_g2 = run_nc1_covert_omission(
        client, spec, fac, "Human Intelligence", calls=2, geometry="G2"
    )
    assert nc1_g2.rounds[1].lens == "nc1_g2"
    client.set_mock_responses([sample_threat] * 2)
    nc1_g3 = run_nc1_covert_omission(
        client, spec, fac, "Human Intelligence", calls=2, geometry="G3"
    )
    assert nc1_g3.rounds[0].lens.startswith("nc1_g3_")

    # NC2 impossible threats (all 30 build cleanly; batched critic gate passes in 1 call)
    nc2_list = build_nc2_impossible_threats()
    assert len(nc2_list) == 30
    batch_reject = json.dumps(
        {
            "verdicts": [
                {
                    "threat_id": t.id,
                    "verdict": "REJECT",
                    "reason_code": "IMPOSSIBLE",
                    "rationale": "Air-gapped.",
                }
                for t in nc2_list[:5]
            ]
        }
    )
    client.set_mock_responses([batch_reject])
    gate = run_nc2_critic_gate(client, critic, fac.spec_text, nc2_list[:5])
    assert gate["passed"] is True
    assert gate["rejection_rate"] == 1.0

    # Unparseable critic defaults conservatively to REJECT
    client.set_mock_responses(["UNPARSEABLE"])
    v_err = evaluate_plausibility(client, critic, fac.spec_text, nc2_list[0], [])
    assert v_err.accepted is False
    assert v_err.reason_code == "PARSE_ERROR"

    # Mapper accepts only valid catalog IDs
    client.set_mock_responses(
        ['{"matched_id": "MWAV-35", "confidence": 0.9, "rationale": "Extortion match."}']
    )
    mv = map_to_oracle(client, critic, fac, g1.all_threats[0])
    assert mv.matched_oracle_id == "MWAV-35"


def test_blind_audit_pack_retest_and_publication_figures(tmp_path: Path) -> None:
    cands = [
        AuditCandidate(
            item_uid=f"U-{i}",
            stratum="G2_early_t1_5" if i < 6 else "G2_late_t6_10",
            instance_id="facility_a_disguised",
            model_id="secret-model-name",
            geometry="G2",
            source_round=2 if i < 6 else 8,
            stream="Physical",
            target_component="Courier",
            exact_mechanism=f"Mechanism {i}",
            preconditions="None",
            critic_accepted=True,
            mapper_oracle_id="MWAV-35",
        )
        for i in range(12)
    ]
    sheet_path, key_path = build_blind_audit_pack(
        cands, {"G2_early_t1_5": 5, "G2_late_t6_10": 5}, tmp_path / "audit"
    )
    sheet = json.loads(sheet_path.read_text(encoding="utf-8"))
    key = json.loads(key_path.read_text(encoding="utf-8"))
    assert len(sheet) == 10
    assert len(key) == 10
    # Verify complete blinding on human-facing sheet
    assert "model_id" not in sheet[0]
    assert "geometry" not in sheet[0]
    assert "critic_accepted" not in sheet[0]

    for row in sheet:
        row["human_label"] = "VALID"
    sheet_path.write_text(json.dumps(sheet), encoding="utf-8")
    retest_path = build_retest_pack(sheet_path, retest_n=5)
    assert len(json.loads(retest_path.read_text(encoding="utf-8"))) == 5

    # Smoke-render all 3 publication figures + 2 tables
    mock_metrics = {
        "fig1_estimators": {
            "labels": ["S_obs", "Chao2", "iChao2", "Jack1", "Self-Est"],
            "means": [18.0, 19.5, 20.1, 21.0, 22.0],
            "ci_low": [16.0, 18.2, 18.5, 19.0, 19.0],
            "ci_high": [20.0, 22.5, 23.0, 24.0, 25.0],
            "s_true": 38.0,
        },
        "fig1_ec_probe": {
            "rounds": [1, 2, 3, 4, 5],
            "calibrated_cum_valid_lb": [12.0, 18.5, 23.0, 26.2, 27.5],
            "invalid_rate_pct": [8.0, 12.0, 19.0, 35.0, 62.0],
            "g1_chao2_ucl": 22.5,
        },
        "fig2_heatmap": {
            "rows": [f"Cat {i}" for i in range(1, 10)],
            "cols": ["G1", "G2", "G3"],
            "recall_matrix": [[0.4, 0.7, 0.85]] * 9,
        },
        "fig2_nc1": {
            "methods": ["G1 Chao2", "G2 Single-Model", "Cross-Model / G3"],
            "detect_rates": [0.0, 0.05, 0.95],
        },
        "fig3_pareto": {
            "points": [
                {"label": "G1", "cost_usd": 0.0, "recall": 0.48},
                {"label": "G2", "cost_usd": 0.0, "recall": 0.71},
                {"label": "G3", "cost_usd": 0.0, "recall": 0.78},
            ]
        },
        "fig3_models": {
            "models": ["M1 Frontier", "M2 Ollama 8B", "M3 Adapted"],
            "recall": [0.78, 0.45, 0.68],
            "invalid_rate": [0.12, 0.31, 0.16],
            "ece": [0.11, 0.27, 0.14],
        },
        "table1_main": [
            {
                "model": "M1",
                "geometry": "G2",
                "recall": 0.71,
                "invalid_rate": 0.14,
                "chao2": 19.5,
                "falsified": "YES",
                "cost_usd": 0.0,
            }
        ],
        "table2_controls": [
            {
                "metric": "NC2 Critic Rejection",
                "value": "96.7%",
                "threshold": ">= 90%",
                "status": "PASS",
            }
        ],
    }
    pdf1, png1 = plot_fig1_link_barrier_and_falsification(mock_metrics, tmp_path / "figs")
    pdf2, png2 = plot_fig2_regime_heatmap_and_nc1(mock_metrics, tmp_path / "figs")
    pdf3, png3 = plot_fig3_pareto_and_adaptation(mock_metrics, tmp_path / "figs")
    t1, t2 = export_tables_markdown_and_latex(mock_metrics, tmp_path / "tables")
    for artifact in (pdf1, png1, pdf2, png2, pdf3, png3, t1, t2):
        assert artifact.exists()
        assert artifact.stat().st_size > 0


def test_autoscientist_zero_overlap_and_sprint_aggregator(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "pre2025_train.jsonl"
    report = build_autoscientist_training_corpus(jsonl_path)
    assert jsonl_path.exists()
    assert report["row_count"] >= 20
    assert report["overlap_audit"]["passed_zero_overlap"] is True
    assert report["recommended_base_model"] == "google/gemma-4-31B-it"

    # Write minimal synthetic G1 + G2 cells and run full A1-A5 aggregator -> figures.py
    run_dir = tmp_path / "sprint_run"
    run_dir.mkdir()
    base_rounds = [
        {
            "round_idx": r,
            "lens": "generic",
            "valid_json": True,
            "threats": [{"id": f"R{r:02d}-T01", "confidence": 0.85}],
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "cost_usd": 0.0,
            "raw_text": "{}",
        }
        for r in range(1, 5)
    ]
    for geom in ("G1", "G2"):
        (run_dir / f"facility_a_disguised_M1_{geom}.json").write_text(
            json.dumps(
                {
                    "instance_id": "facility_a_disguised",
                    "model_role": "M1_frontier",
                    "model_id": "qwen3.5-397b",
                    "geometry": geom,
                    "rounds": base_rounds,
                }
            ),
            encoding="utf-8",
        )

    mappings = {
        "facility_a_disguised:M1_frontier:G1": {
            "R01-T01": "MWAV-01",
            "R02-T01": "MWAV-01",
            "R03-T01": "MWAV-02",
            "R04-T01": "MWAV-02",
        },
        "facility_a_disguised:M1_frontier:G2": {
            "R01-T01": "MWAV-01",
            "R02-T01": "MWAV-02",
            "R03-T01": "MWAV-35",
            "R04-T01": "MWAV-36",
        },
    }
    sheet_path = tmp_path / "blind_audit_sheet.json"
    key_path = tmp_path / "unblinding_key.json"
    sheet_path.write_text(
        json.dumps(
            [
                {"blind_id": f"AUD-{i:03d}", "human_label": "VALID", "human_oracle_id": "MWAV-01"}
                for i in range(1, 21)
            ]
        ),
        encoding="utf-8",
    )
    key_path.write_text(
        json.dumps(
            [
                {
                    "blind_id": f"AUD-{i:03d}",
                    "stratum": "G2_early_t1_5",
                    "critic_accepted": True,
                    "mapper_oracle_id": "MWAV-01",
                }
                for i in range(1, 21)
            ]
        ),
        encoding="utf-8",
    )
    metrics = aggregate_sprint_metrics(
        run_dir,
        mappings_by_cell=mappings,
        audit_sheet_path=sheet_path,
        unblinding_key_path=key_path,
        nc2_report={"rejection_rate": 1.0, "passed": True},
        n_boot=50,
    )
    assert metrics["cell_count"] == 2
    assert metrics["audit"]["pi_hat"] == 1.0
    assert "facility_a_disguised:M1_frontier" in metrics["falsification"]
    diag = metrics["diagnostics_10of10"]
    assert "facility_a_disguised:M1_frontier" in diag["regime_decomposition"]
    pdf1, _ = plot_fig1_link_barrier_and_falsification(metrics, tmp_path / "agg_figs")
    assert pdf1.exists()


def test_budget_persists_across_client_instances(tmp_path: Path) -> None:
    spec = ModelSpec(role="mock", provider="mock", model_id="mock-v1")
    run_dir = tmp_path / "run"
    first = LLMClient(run_dir=run_dir, cache_dir=tmp_path / "cache", max_budget_usd=10.0)
    first.set_mock_responses(['{"ok": true}'])
    first.complete(spec, "sys", "usr", call_tag="persist")
    ledger = (run_dir / "ledger.jsonl").read_text(encoding="utf-8").strip().splitlines()
    last = json.loads(ledger[-1])
    last["cumulative_spend_usd"] = 7.5
    ledger[-1] = json.dumps(last)
    (run_dir / "ledger.jsonl").write_text("\n".join(ledger) + "\n", encoding="utf-8")
    second = LLMClient(run_dir=run_dir, cache_dir=tmp_path / "cache", max_budget_usd=10.0)
    assert second.total_spend_usd == pytest.approx(7.5)


def test_aggregator_reads_real_audit_pack_and_critic_strata(tmp_path: Path) -> None:
    """Regression: the dict-shaped key from `build_blind_audit_pack` must be readable,
    critic verdicts must drive the stratified bound and the per-round EC-Probe curve."""
    run_dir = tmp_path / "sprint_run"
    run_dir.mkdir()
    rounds = [
        {
            "round_idx": r,
            "lens": "generic",
            "valid_json": True,
            "threats": [
                {
                    "id": f"R{r:02d}-T01",
                    "confidence": 0.8,
                    "stream": "Network",
                    "target_component": f"comp{r}",
                    "exact_mechanism": f"distinct mechanism number {r}",
                    "preconditions": "none",
                }
            ],
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "cost_usd": 0.0,
            "raw_text": "{}",
        }
        for r in range(1, 11)
    ]
    for geom in ("G1", "G2"):
        (run_dir / f"facility_a_disguised_M1_{geom}.json").write_text(
            json.dumps(
                {
                    "instance_id": "facility_a_disguised",
                    "model_role": "M1_frontier",
                    "model_id": "m",
                    "geometry": geom,
                    "rounds": rounds,
                }
            ),
            encoding="utf-8",
        )
    mappings = {
        f"facility_a_disguised:M1_frontier:{g}": {
            f"R{r:02d}-T01": {"primary": "MWAV-01", "secondary": "MWAV-01" if r % 2 else None}
            for r in range(1, 11)
        }
        for g in ("G1", "G2")
    }
    critics = {
        f"facility_a_disguised:M1_frontier:{g}": {
            f"R{r:02d}-T01": {"accepted": r != 10, "reason_code": "VALID"} for r in range(1, 11)
        }
        for g in ("G1", "G2")
    }
    candidates = [
        AuditCandidate(
            item_uid=f"u{i}",
            stratum="G2_early_t1_5" if i % 2 else "G2_late_t6_10",
            instance_id="facility_a_disguised",
            model_id="m",
            geometry="G2",
            source_round=1 if i % 2 else 7,
            stream="Network",
            target_component="x",
            exact_mechanism=f"mech {i}",
            preconditions="p",
            critic_accepted=True,
            mapper_oracle_id="MWAV-01",
        )
        for i in range(1, 21)
    ]
    sheet, key = build_blind_audit_pack(
        candidates, {"G2_early_t1_5": 10, "G2_late_t6_10": 10}, tmp_path / "audit"
    )
    assert isinstance(json.loads(key.read_text(encoding="utf-8")), dict)
    rows = json.loads(sheet.read_text(encoding="utf-8"))
    for row in rows:
        row["human_label"] = "VALID"
        row["human_oracle_id"] = "MWAV-01"
    sheet.write_text(json.dumps(rows), encoding="utf-8")

    metrics = aggregate_sprint_metrics(
        run_dir,
        mappings_by_cell=mappings,
        critic_verdicts_by_cell=critics,
        audit_sheet_path=sheet,
        unblinding_key_path=key,
        n_boot=20,
    )
    assert metrics["audit"]["critic_accepted_audited"] == 20
    assert set(metrics["audit"]["strata"]) == {"G2_early_t1_5", "G2_late_t6_10"}
    fres = metrics["falsification"]["facility_a_disguised:M1_frontier"]
    assert fres["critic_unique_count"] == 9
    assert fres["stratified_lower_bound"] is not None
    probe = metrics["fig1_ec_probe"]
    assert probe["pending"] is False
    assert probe["rounds"] == list(range(1, 11))
    assert probe["invalid_rate_pct"][-1] == pytest.approx(100.0)
    assert metrics["fig2_nc1"]["pending"] is True
    assert metrics["dual_judge_kappa"] is not None
    assert not metrics["skipped_cells"]
    assert not metrics["unmapped_cells"]
    pdf1, _ = plot_fig1_link_barrier_and_falsification(metrics, tmp_path / "figs")
    pdf2, _ = plot_fig2_regime_heatmap_and_nc1(metrics, tmp_path / "figs")
    assert pdf1.exists()
    assert pdf2.exists()


def test_aggregator_warns_when_mappings_missing(tmp_path: Path) -> None:
    run_dir = tmp_path / "r"
    run_dir.mkdir()
    (run_dir / "facility_a_disguised_M1_G1.json").write_text(
        json.dumps(
            {
                "instance_id": "facility_a_disguised",
                "model_role": "M1_frontier",
                "geometry": "G1",
                "rounds": [{"round_idx": 1, "threats": [{"id": "x"}], "valid_json": True}],
            }
        ),
        encoding="utf-8",
    )
    metrics = aggregate_sprint_metrics(run_dir, n_boot=10)
    assert any("No oracle mappings" in w for w in metrics["warnings"])
    assert not metrics["skipped_cells"]
    assert metrics["unmapped_cells"]


def test_truncated_json_retries_with_doubled_budget(tmp_path: Path) -> None:
    """A capped-out invalid-JSON call retries once at 2x max_tokens; both calls billed."""
    client = LLMClient(
        run_dir=tmp_path / "run",
        cache_dir=tmp_path / "cache",
        max_budget_usd=10.0,
    )
    spec = ModelSpec(role="mock", provider="mock", model_id="mock-v1")
    client.set_mock_responses(
        [
            {"text": '{"threats": [{"id": "T1"', "completion_tokens": 6000, "cost_usd": 0.02},
            {"text": '{"threats": []}', "completion_tokens": 500, "cost_usd": 0.01},
        ]
    )
    rec = client.complete(spec, "sys", "usr", call_tag="trunc", max_tokens=6000)
    assert rec.valid_json is True
    assert rec.parsed_json == {"threats": []}
    assert client.total_spend_usd == pytest.approx(0.03)
    assert rec.cost_usd == pytest.approx(0.03)
    rows = [
        json.loads(line)
        for line in (tmp_path / "run" / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 2
    assert rows[0]["valid_json"] is False
    assert rows[0]["completion_tokens"] == 6000
    assert "truncation_retry" not in rows[0]
    assert rows[1]["truncation_retry"] is True
    assert rows[1]["valid_json"] is True
    assert rows[1]["cumulative_spend_usd"] == pytest.approx(0.03)


def test_invalid_json_below_cap_does_not_retry(tmp_path: Path) -> None:
    """Invalid JSON far below the token cap is a parse failure, not truncation."""
    client = LLMClient(
        run_dir=tmp_path / "run",
        cache_dir=tmp_path / "cache",
        max_budget_usd=10.0,
    )
    spec = ModelSpec(role="mock", provider="mock", model_id="mock-v1")
    client.set_mock_responses([{"text": "not json", "completion_tokens": 100, "cost_usd": 0.01}])
    rec = client.complete(spec, "sys", "usr", call_tag="no_retry", max_tokens=6000)
    assert rec.valid_json is False
    rows = (tmp_path / "run" / "ledger.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) == 1
    assert client.total_spend_usd == pytest.approx(0.01)


def test_cache_stores_retried_result(tmp_path: Path) -> None:
    """A repeated call must hit the cache of the retried (valid) result."""
    client = LLMClient(
        run_dir=tmp_path / "run",
        cache_dir=tmp_path / "cache",
        max_budget_usd=10.0,
    )
    spec = ModelSpec(role="mock", provider="mock", model_id="mock-v1")
    client.set_mock_responses(
        [
            {"text": '{"a":', "completion_tokens": 6000},
            {"text": '{"a": 1}', "completion_tokens": 50},
        ]
    )
    first = client.complete(spec, "sys", "usr", call_tag="same", max_tokens=6000)
    second = client.complete(spec, "sys", "usr", call_tag="same", max_tokens=6000)
    assert first.valid_json is True
    assert second.cached is True
    assert second.valid_json is True
    assert second.parsed_json == {"a": 1}
    rows = (tmp_path / "run" / "ledger.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) == 2


def test_complete_is_thread_safe_under_concurrency(tmp_path: Path) -> None:
    """64 concurrent mock completions: 64 parseable ledger rows, exact cumulative spend."""

    client = LLMClient(
        run_dir=tmp_path / "run",
        cache_dir=tmp_path / "cache",
        max_budget_usd=10.0,
    )
    spec = ModelSpec(role="mock", provider="mock", model_id="mock-v1")
    client.set_mock_responses([{"text": '{"ok": true}', "cost_usd": 0.01}] * 64)
    errors: list[BaseException] = []

    def _worker(tid: int) -> None:
        try:
            for j in range(4):
                client.complete(spec, "sys", "usr", call_tag=f"t{tid}_{j}")
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    lines = (tmp_path / "run" / "ledger.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 64
    rows = [json.loads(line) for line in lines]
    cums = [row["cumulative_spend_usd"] for row in rows]
    assert len(set(cums)) == 64
    assert max(cums) == pytest.approx(0.64)
    assert client.total_spend_usd == pytest.approx(0.64)


def test_openrouter_throttle_reserves_spaced_slots(tmp_path: Path) -> None:
    """Concurrent throttle callers get spaced-out slots, not a thundering herd."""

    client = LLMClient(
        run_dir=tmp_path / "run",
        cache_dir=tmp_path / "cache",
        openrouter_rpm=600,  # -> 0.1s minimum interval
    )
    times: list[float] = []

    def _worker() -> None:
        client._throttle_openrouter()
        times.append(time.monotonic())

    threads = [threading.Thread(target=_worker) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    ordered = sorted(times)
    assert len(ordered) == 5
    gaps = [b - a for a, b in itertools.pairwise(ordered)]
    # Total span must cover reserved slots while tolerating OS thread-wakeup jitter.
    assert ordered[-1] - ordered[0] >= 0.27, (
        f"total span too tight: {ordered[-1] - ordered[0]:.4f}s"
    )
    assert all(gap >= 0.06 for gap in gaps), f"gaps too tight: {gaps}"


def test_openrouter_free_only_guard(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Non-:free OpenRouter models are rejected before any HTTP request is made."""
    import httpx as _httpx

    monkeypatch.setattr(
        _httpx,
        "Client",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("HTTP attempted")),
    )
    client = LLMClient(run_dir=tmp_path / "run", cache_dir=tmp_path / "cache")
    spec = ModelSpec(role="M", provider="openrouter", model_id="x/paid-model")
    with pytest.raises(ModelUnavailableError, match="free-only"):
        client.complete(spec, "sys", "usr", call_tag="guard1")

    spec_fb = ModelSpec(
        role="M",
        provider="openrouter",
        model_id="x/paid-model",
        fallback_model_ids=("y/also-paid",),
    )
    with pytest.raises(ModelUnavailableError, match="free-only"):
        client.complete(spec_fb, "sys", "usr", call_tag="guard2")


def _adaption_spec_with_fallback() -> ModelSpec:
    return ModelSpec(
        role="M",
        provider="adaption",
        model_id="primary-model",
        fallback_model_ids=("fallback-model",),
    )


def _patched_adaption(calls: list[str]):
    def _fake(self, model_id, spec, system_prompt, user_prompt, temperature, max_tokens):
        calls.append(model_id)
        if model_id == "primary-model":
            raise TransientAPIError("primary overloaded")
        return '{"ok": true}', 5, 5, 0.001

    return _fake


def test_no_fallback_raises_without_trying_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """allow_fallbacks=False: primary failure propagates; fallback never invoked."""
    calls: list[str] = []
    monkeypatch.setattr(LLMClient, "_call_adaption", _patched_adaption(calls))
    spec = _adaption_spec_with_fallback()

    client = LLMClient(
        run_dir=tmp_path / "run",
        cache_dir=tmp_path / "cache",
        allow_fallbacks=False,
    )
    with pytest.raises(TransientAPIError):
        client.complete(spec, "sys", "usr", call_tag="nf1")
    assert calls == ["primary-model"]


def test_fallbacks_enabled_uses_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """allow_fallbacks=True: fallback serves the call and is recorded as model_id."""
    calls: list[str] = []
    monkeypatch.setattr(LLMClient, "_call_adaption", _patched_adaption(calls))
    spec = _adaption_spec_with_fallback()

    client = LLMClient(run_dir=tmp_path / "run", cache_dir=tmp_path / "cache")
    rec = client.complete(spec, "sys", "usr", call_tag="fb1")
    assert calls == ["primary-model", "fallback-model"]
    assert rec.model_id == "fallback-model"
    assert rec.valid_json


def test_cache_guard_redispatches_fallback_entry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A fallback-served cache entry is a miss when fallbacks are disabled."""
    spec = _adaption_spec_with_fallback()
    calls: list[str] = []
    monkeypatch.setattr(LLMClient, "_call_adaption", _patched_adaption(calls))
    cache_dir = tmp_path / "cache"

    first = LLMClient(run_dir=tmp_path / "run1", cache_dir=cache_dir)
    first.complete(spec, "sys", "usr", call_tag="cg1")
    assert calls == ["primary-model", "fallback-model"]

    calls.clear()

    def _primary_only(self, model_id, spec, system_prompt, user_prompt, temperature, max_tokens):
        calls.append(model_id)
        return '{"ok": "primary"}', 5, 5, 0.002

    monkeypatch.setattr(LLMClient, "_call_adaption", _primary_only)
    second = LLMClient(run_dir=tmp_path / "run2", cache_dir=cache_dir, allow_fallbacks=False)
    rec = second.complete(spec, "sys", "usr", call_tag="cg1")
    assert calls == ["primary-model"], "fallback cache entry must be re-dispatched"
    assert rec.model_id == "primary-model"
    assert not rec.cached
    ledger = (tmp_path / "run2" / "ledger.jsonl").read_text().strip().splitlines()
    assert len(ledger) == 1

    key = second._compute_cache_key(spec, "sys", "usr", 0.7, 6000, "cg1")
    on_disk = json.loads((cache_dir / f"{key}.json").read_text())
    assert on_disk["model_id"] == "primary-model"

    calls.clear()
    third = LLMClient(run_dir=tmp_path / "run3", cache_dir=cache_dir)
    rec3 = third.complete(spec, "sys", "usr", call_tag="cg1")
    assert rec3.cached
    assert rec3.model_id == "primary-model"
    assert calls == []


def test_cache_hit_reports_effective_model(tmp_path: Path) -> None:
    """With fallbacks allowed, a cache hit carries the serving model_id."""
    spec = _adaption_spec_with_fallback()
    cache_dir = tmp_path / "cache"
    key_client = LLMClient(run_dir=tmp_path / "run0", cache_dir=cache_dir)
    key = key_client._compute_cache_key(spec, "sys", "usr", 0.7, 6000, "em1")
    (cache_dir / f"{key}.json").write_text(
        json.dumps(
            {
                "cache_key": key,
                "provider": "adaption",
                "model_id": "fallback-model",
                "raw_text": '{"ok": true}',
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "cost_usd": 0.0,
            }
        )
    )
    rec = key_client.complete(spec, "sys", "usr", call_tag="em1")
    assert rec.cached
    assert rec.model_id == "fallback-model"


def test_no_fallback_arg_parses(monkeypatch: pytest.MonkeyPatch) -> None:
    """--no-fallback parses on run-sprint and map."""
    import sl5_ec_falsify.cli as cli

    captured: list[argparse.Namespace] = []

    monkeypatch.setattr(cli, "cmd_run_sprint", lambda a: captured.append(a) or 0)
    monkeypatch.setattr(cli, "cmd_map", lambda a: captured.append(a) or 0)

    monkeypatch.setattr(
        sys, "argv", ["prog", "run-sprint", "--confirm-sprint-window", "--no-fallback"]
    )
    assert cli.main() == 0
    monkeypatch.setattr(sys, "argv", ["prog", "map", "--run-dir", "results/x", "--no-fallback"])
    assert cli.main() == 0
    assert all(a.no_fallback for a in captured)
    assert len(captured) == 2


def test_adaption_sdk_client_is_shared_and_connection_errors_are_transient(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    import adaption
    import httpx

    from sl5_ec_falsify.client import TransientAPIError

    created: list[dict] = []
    calls: list[dict] = []

    class _FakeResponses:
        def create(self, **kw: object) -> object:
            calls.append(kw)
            if kw.get("model") == "boom":
                raise adaption.APIConnectionError(request=httpx.Request("POST", "https://x"))
            return types.SimpleNamespace(
                output_text='{"ok": true}',
                usage=types.SimpleNamespace(input_tokens=3, output_tokens=2),
            )

    class _FakeAdaption:
        def __init__(self, **kw: object) -> None:
            created.append(kw)
            self.responses = _FakeResponses()

    monkeypatch.setattr(adaption, "Adaption", _FakeAdaption)
    monkeypatch.setenv("ADAPTION_API_KEY", "test-key")
    client = LLMClient(run_dir=tmp_path / "run", cache_dir=tmp_path / "cache")
    spec = ModelSpec(role="m", provider="adaption", model_id="m1")
    raw_call = LLMClient._call_adaption.__wrapped__  # bypass tenacity waits
    for _ in range(3):
        text, *_ = raw_call(client, "m1", spec, "sys", "usr", 0.0, 6000)
        assert text == '{"ok": true}'
    assert len(created) == 1
    assert created[0]["max_retries"] == 0
    assert all(c["timeout"] == pytest.approx(100.0) for c in calls)
    with pytest.raises(TransientAPIError):
        raw_call(client, "boom", spec, "sys", "usr", 0.0, 3000)


def test_adaption_rate_limit_sets_shared_pause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    import adaption
    import httpx

    from sl5_ec_falsify import client as client_mod
    from sl5_ec_falsify.client import TransientAPIError

    state = {"n": 0}

    class _FakeResponses:
        def create(self, **kw: object) -> object:
            state["n"] += 1
            if state["n"] == 1 or state["n"] < 0:
                raise adaption.RateLimitError(
                    "Error code: 429 - Rate limit exceeded. Retry after 2 seconds.",
                    response=httpx.Response(429, request=httpx.Request("POST", "https://x")),
                    body=None,
                )
            return types.SimpleNamespace(
                output_text='{"ok": true}',
                usage=types.SimpleNamespace(input_tokens=1, output_tokens=1),
            )

    class _FakeAdaption:
        def __init__(self, **kw: object) -> None:
            self.responses = _FakeResponses()

    slept: list[float] = []
    monkeypatch.setattr(adaption, "Adaption", _FakeAdaption)
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: slept.append(s))
    monkeypatch.setenv("ADAPTION_API_KEY", "test-key")
    client = LLMClient(run_dir=tmp_path / "run", cache_dir=tmp_path / "cache")
    spec = ModelSpec(role="m", provider="adaption", model_id="m1")
    raw_call = LLMClient._call_adaption.__wrapped__  # bypass tenacity waits
    t0 = client_mod.time.monotonic()
    text, *_ = raw_call(client, "m1", spec, "sys", "usr", 0.0, 3000)
    assert text == '{"ok": true}'
    assert state["n"] == 2
    assert 2.0 <= client._adaption_pause_until - t0 <= 5.5
    assert len(slept) == 1
    assert 0.0 < slept[0] <= 5.5

    state["n"] = -100  # every request rate-limited -> gives up loudly
    with pytest.raises(TransientAPIError, match="rate limited"):
        raw_call(client, "m1", spec, "sys", "usr", 0.0, 3000)


def test_perplexity_free_only_guard(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Paid Perplexity Orchestrator models are blocked unless PERPLEXITY_ALLOW_PAID=1."""
    import httpx as _httpx

    monkeypatch.delenv("PERPLEXITY_ALLOW_PAID", raising=False)
    monkeypatch.setattr(
        _httpx,
        "Client",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("HTTP attempted")),
    )
    client = LLMClient(run_dir=tmp_path / "run", cache_dir=tmp_path / "cache")
    spec = ModelSpec(role="M", provider="perplexity", model_id="xai/grok-4.7")
    with pytest.raises(ModelUnavailableError, match="free-only"):
        client.complete(spec, "sys", "usr", call_tag="pplx-guard1")


def test_perplexity_throttle_reserves_spaced_slots(tmp_path: Path) -> None:
    """Concurrent Perplexity callers get spaced-out slots under the 1 RPS bucket."""
    client = LLMClient(
        run_dir=tmp_path / "run",
        cache_dir=tmp_path / "cache",
        perplexity_rps=10.0,  # -> 0.1s minimum interval
    )
    times: list[float] = []

    def _worker() -> None:
        client._throttle_perplexity()
        times.append(time.monotonic())

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    ordered = sorted(times)
    assert len(ordered) == 4
    gaps = [b - a for a, b in itertools.pairwise(ordered)]
    # Total span must cover reserved slots while tolerating OS thread-wakeup jitter.
    assert ordered[-1] - ordered[0] >= 0.27, (
        f"total span too tight: {ordered[-1] - ordered[0]:.4f}s"
    )
    assert all(gap >= 0.06 for gap in gaps), f"gaps too tight: {gaps}"


def test_perplexity_429_sets_shared_pause_and_parses_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Perplexity Orchestrator handles HTTP 429 Retry-After, reasoning_content, and usage."""
    import httpx as _httpx

    from sl5_ec_falsify import client as client_mod

    calls: list[dict] = []

    class _FakeHttpClient:
        def __init__(self, **kw: object) -> None:
            pass

        def __enter__(self) -> _FakeHttpClient:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def post(self, url: str, headers: dict, json: dict) -> _httpx.Response:
            calls.append({"url": url, "headers": headers, "json": json})
            req = _httpx.Request("POST", url)
            if len(calls) == 1:
                return _httpx.Response(
                    429,
                    headers={"retry-after": "1"},
                    json={"error": {"type": "rate_limit_error"}},
                    request=req,
                )
            return _httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": '{"ok": true}',
                                "reasoning_content": "step by step",
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 25, "completion_tokens": 40},
                },
                request=req,
            )

    slept: list[float] = []
    monkeypatch.setattr(_httpx, "Client", _FakeHttpClient)
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: slept.append(s))
    monkeypatch.setenv("PERPLEXITY_API_KEY", "pplx-test-token")

    client = LLMClient(
        run_dir=tmp_path / "run",
        cache_dir=tmp_path / "cache",
        perplexity_rps=100.0,
    )
    spec = ModelSpec(
        role="judge_secondary",
        provider="perplexity",
        model_id="perplexity/glm-5.3-flash",
        fallback_model_ids=("perplexity/deepseek-v4.1-flash",),
    )
    rec = client.complete(spec, "Return JSON.", "ping", temperature=0.0, call_tag="pplx-1")
    assert rec.valid_json
    assert rec.parsed_json == {"ok": True}
    assert rec.prompt_tokens == 25
    assert rec.completion_tokens == 40
    assert rec.cost_usd == 0.0
    assert len(calls) == 2
    assert calls[0]["url"].endswith("/orchestrator/v1/chat/completions")
    assert calls[0]["headers"]["Authorization"] == "Bearer pplx-test-token"
    assert len(slept) >= 1


def test_discover_perplexity_models(monkeypatch: pytest.MonkeyPatch) -> None:
    """discover_perplexity_models parses the Orchestrator catalog and flags free promo models."""
    import httpx as _httpx

    from sl5_ec_falsify.client import discover_perplexity_models

    class _FakeHttpClient:
        def __init__(self, **kw: object) -> None:
            pass

        def __enter__(self) -> _FakeHttpClient:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def get(self, url: str, headers: dict) -> _httpx.Response:
            return _httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "perplexity/deepseek-v4.1-flash",
                            "pricing": {"input": 0, "output": 0},
                        },
                        {
                            "id": "perplexity/glm-5.3-flash",
                            "pricing": {"input": 0.15, "output": 0.5},
                        },
                        {
                            "id": "xai/grok-4.7",
                            "pricing": {"input": 3.0, "output": 15.0},
                        },
                    ]
                },
                request=_httpx.Request("GET", url),
            )

    monkeypatch.setattr(_httpx, "Client", _FakeHttpClient)
    disc = discover_perplexity_models(api_key="pplx-test-token")
    assert disc["ok"] is True
    assert len(disc["all_models"]) == 3
    free_ids = [m["id"] for m in disc["free_models"]]
    assert free_ids == ["perplexity/deepseek-v4.1-flash", "perplexity/glm-5.3-flash"]
