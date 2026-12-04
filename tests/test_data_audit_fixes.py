"""Regression tests for calibration telemetry, CISA G2 prompt drift, batched mapper & figures."""

from __future__ import annotations

import json
from pathlib import Path

from sl5_ec_falsify.analysis import aggregate_sprint_metrics
from sl5_ec_falsify.client import LLMClient, ModelSpec, extract_json_payload
from sl5_ec_falsify.figures import (
    export_tables_markdown_and_latex,
    plot_fig1_link_barrier_and_falsification,
    plot_fig2_regime_heatmap_and_nc1,
    plot_fig3_pareto_and_adaptation,
)
from sl5_ec_falsify.geometries import ThreatItem, _g2_followup_prompt
from sl5_ec_falsify.judge import batch_map_to_oracle
from sl5_ec_falsify.oracles import OracleItem, SecurityInstance


def _dummy_instance(suite: str = "cisa_calibration") -> SecurityInstance:
    return SecurityInstance(
        instance_id="cisa_test" if suite.startswith("cisa") else "facility_a_disguised",
        suite=suite,
        title="Dummy Instance",
        spec_text="Observed adversary used Ligolo and scheduled task SpaceAgentTaskMgrSHR.",
        oracle_items=[
            OracleItem("T1190", "Initial Access", "Exploit Public-Facing Application"),
            OracleItem("T1572", "Command and Control", "Protocol Tunneling"),
        ],
    )


def test_g2_followup_prompt_branches_cisa_vs_facility() -> None:
    cisa_inst = _dummy_instance("cisa_calibration")
    fac_inst = _dummy_instance("facility_a")

    cisa_prompt = _g2_followup_prompt(cisa_inst, ["[Network] VPN: CVE-2024-3400"])
    fac_prompt = _g2_followup_prompt(fac_inst, ["[Physical] Vault: Mantrap tailgating"])

    assert "ALREADY_EXTRACTED" in cisa_prompt
    assert "explicitly evidenced in the report" in cisa_prompt
    assert "nation-state adversary could STILL steal" not in cisa_prompt

    assert "ALREADY_ELIMINATED" in fac_prompt
    assert "do(fix(ALREADY_ELIMINATED))" in fac_prompt


def test_batch_map_to_oracle_with_missing_id_fallback(tmp_path: Path) -> None:
    client = LLMClient(run_dir=tmp_path / "run", cache_dir=tmp_path / "cache")
    spec = ModelSpec(role="critic_primary", provider="mock", model_id="mock-judge")
    inst = _dummy_instance("cisa_calibration")
    cands = [
        ThreatItem(
            id="R01-T01",
            stream="Network",
            target_component="VPN",
            exact_mechanism="Exploit CVE",
        ),
        ThreatItem(
            id="R01-T02",
            stream="Network",
            target_component="Host",
            exact_mechanism="Ligolo tunnel",
        ),
    ]
    client.set_mock_responses(
        [
            json.dumps(
                {
                    "mappings": [
                        {
                            "threat_id": "R01-T01",
                            "matched_id": "T1190",
                            "confidence": 0.9,
                            "rationale": "Exploit matches T1190.",
                        }
                    ]
                }
            ),
            json.dumps(
                {
                    "matched_id": "T1572",
                    "confidence": 0.85,
                    "rationale": "Tunneling matches T1572.",
                }
            ),
        ]
    )
    verdicts = batch_map_to_oracle(client, spec, inst, cands, batch_size=6)
    assert [v.matched_oracle_id for v in verdicts] == ["T1190", "T1572"]


def test_critic_gates_verified_recall_and_zero_dollar_pareto(tmp_path: Path) -> None:
    run_dir = tmp_path / "calib_run"
    run_dir.mkdir(parents=True)
    cell_g2 = {
        "instance_id": "cisa_aa24-241a",
        "model_role": "M1_frontier",
        "model_id": "qwen3.5-397b",
        "geometry": "G2",
        "rounds": [
            {
                "round_idx": 1,
                "lens": "ec_probe",
                "valid_json": True,
                "prompt_tokens": 1000,
                "completion_tokens": 500,
                "cost_usd": 0.0,
                "threats": [
                    {
                        "id": "R01-T01",
                        "stream": "Network",
                        "target_component": "VPN",
                        "exact_mechanism": "Exploit CVE-2024-3400",
                        "confidence": 0.9,
                    }
                ],
            },
            {
                "round_idx": 2,
                "lens": "ec_probe",
                "valid_json": True,
                "prompt_tokens": 1200,
                "completion_tokens": 600,
                "cost_usd": 0.0,
                "threats": [
                    {
                        "id": "R02-T01",
                        "stream": "Network",
                        "target_component": "DNS",
                        "exact_mechanism": "Generic ungrounded DNS tunneling brainstorm",
                        "confidence": 0.7,
                    }
                ],
            },
        ],
    }
    (run_dir / "cisa_aa24-241a_M1_frontier_G2.json").write_text(
        json.dumps(cell_g2), encoding="utf-8"
    )
    mappings = {
        "cisa_aa24-241a:M1_frontier:G2": {
            "R01-T01": {"primary": "T1190", "secondary": "T1190"},
            "R02-T01": {"primary": "T1572", "secondary": "T1572"},
        }
    }
    critics = {
        "cisa_aa24-241a:M1_frontier:G2": {
            "R01-T01": {"accepted": True, "reason_code": "VALID"},
            "R02-T01": {"accepted": False, "reason_code": "GENERIC"},
        }
    }
    metrics = aggregate_sprint_metrics(
        run_dir,
        mappings_by_cell=mappings,
        critic_verdicts_by_cell=critics,
        n_boot=20,
    )
    cs = metrics["cells"][0]
    assert cs["detected_ids"] == ["T1190"]
    assert cs["raw_recall"] > cs["recall"]
    assert cs["total_tokens"] == 3300
    assert all(len(lbl) <= 28 and not lbl.endswith(" ") for lbl in metrics["fig2_heatmap"]["rows"])

    fig_dir = tmp_path / "figs"
    tab_dir = tmp_path / "tables"
    plot_fig1_link_barrier_and_falsification(metrics, fig_dir)
    plot_fig2_regime_heatmap_and_nc1(metrics, fig_dir)
    plot_fig3_pareto_and_adaptation(metrics, fig_dir)
    export_tables_markdown_and_latex(metrics, tab_dir)
    assert (fig_dir / "fig3_pareto_adaptation.png").exists()
    assert (tab_dir / "table1_main.tex").exists()
    assert (tab_dir / "table2_controls.tex").exists()
    assert (tab_dir / "table3_regimes.tex").exists()
    assert "\\newcommand{\\MetricCellCount}{1}" in (tab_dir / "paper_macros.tex").read_text(
        encoding="utf-8"
    )


def test_extract_json_repairs_dropped_closing_bracket() -> None:
    malformed = (
        '{"verdicts": [{"threat_id": "R01-T01", "verdict": "ACCEPT", '
        '"reason_code": "VALID", "rationale": "Grounded in report."}}'
    )
    parsed, valid = extract_json_payload(malformed)
    assert valid is True
    assert isinstance(parsed, dict)
    assert parsed["verdicts"][0]["threat_id"] == "R01-T01"
    # Mid-stream truncated JSON (unclosed outer braces) must remain invalid so retry fires
    assert extract_json_payload('{"threats": [{"id": "T1"') == (None, False)
