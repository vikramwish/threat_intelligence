"""Offline tests for the pre-sprint calibration path through map/analyze/build-audit.

All tests use `tmp_path` only and make NO live API calls. Only the pre-2025
calibration instance `cisa_aa24-241a` is used for synthetic run cells, so none of
the 13 held-out evaluation instances are "touched".
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from sl5_ec_falsify import cli
from sl5_ec_falsify.analysis import aggregate_sprint_metrics, load_instance_lookup
from sl5_ec_falsify.client import LLMClient, ModelSpec
from sl5_ec_falsify.oracles import load_all_13_eval_instances

CALIB_ID = "cisa_aa24-241a"
MROLE = "M1_frontier"


def _threat(tid: str, mech: str, conf: float = 0.7) -> dict[str, Any]:
    return {
        "id": tid,
        "stream": "Network",
        "target_component": "Edge VPN appliance",
        "exact_mechanism": mech,
        "preconditions": "Internet-exposed management interface",
        "confidence": conf,
    }


def _cell(geometry: str, rounds: list[list[dict[str, Any]]]) -> dict[str, Any]:
    return {
        "instance_id": CALIB_ID,
        "model_role": MROLE,
        "model_id": "synthetic/model-x",
        "geometry": geometry,
        "rounds": [
            {
                "round_idx": idx,
                "lens": "generic",
                "valid_json": True,
                "threats": threats,
                "cost_usd": 0.001,
            }
            for idx, threats in enumerate(rounds, start=1)
        ],
    }


@pytest.fixture
def calib_run_dir(tmp_path: Path) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    """Synthetic calibration run dir with G1 + G2 cells, mappings, and critic verdicts."""
    oids = [o.item_id for o in load_instance_lookup()[CALIB_ID].oracle_items]
    assert len(oids) >= 3
    run_dir = tmp_path / "calibration_run"
    run_dir.mkdir()

    g1 = _cell(
        "G1",
        [
            [_threat("T-01", "Exploit VPN auth bypass"), _threat("T-02", "Phishing for creds")],
            [_threat("T-01", "Exploit VPN auth bypass"), _threat("T-03", "Valid account reuse")],
        ],
    )
    g2 = _cell(
        "G2",
        [
            [_threat("T-01", "Exploit VPN auth bypass")],
            [_threat("T-02", "Phishing for creds"), _threat("T-04", "Impossible teleport")],
            [_threat("T-03", "Valid account reuse")],
        ],
    )
    for payload in (g1, g2):
        out = run_dir / f"{CALIB_ID}_{MROLE}_{payload['geometry']}.json"
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    tmap = {
        "T-01": {"primary": oids[0], "secondary": oids[0]},
        "T-02": {"primary": oids[1], "secondary": None},
        "T-03": {"primary": oids[2], "secondary": oids[2]},
        "T-04": {"primary": None, "secondary": None},
    }
    verdicts = {
        "T-01": {"accepted": True, "reason_code": "VALID"},
        "T-02": {"accepted": True, "reason_code": "VALID"},
        "T-03": {"accepted": True, "reason_code": "VALID"},
        "T-04": {"accepted": False, "reason_code": "VALID"},
    }
    mappings = {f"{CALIB_ID}:{MROLE}:G1": tmap, f"{CALIB_ID}:{MROLE}:G2": tmap}
    critics = {f"{CALIB_ID}:{MROLE}:G1": verdicts, f"{CALIB_ID}:{MROLE}:G2": verdicts}
    (run_dir / "mappings.json").write_text(json.dumps(mappings, indent=2), encoding="utf-8")
    (run_dir / "critic_verdicts.json").write_text(json.dumps(critics, indent=2), encoding="utf-8")
    return run_dir, mappings, critics


def test_load_instance_lookup_includes_calibration_and_eval() -> None:
    lookup = load_instance_lookup()
    assert CALIB_ID in lookup
    eval_ids = {inst.instance_id for inst in load_all_13_eval_instances()}
    assert len(eval_ids) == 13
    assert eval_ids.issubset(lookup)


def test_aggregate_metrics_on_calibration_cells(
    calib_run_dir: tuple[Path, dict[str, Any], dict[str, Any]],
) -> None:
    run_dir, mappings, critics = calib_run_dir
    metrics = aggregate_sprint_metrics(
        run_dir, mappings_by_cell=mappings, critic_verdicts_by_cell=critics, n_boot=20
    )
    assert metrics["cell_count"] == 2
    assert not any("unknown instance" in s["reason"] for s in metrics["skipped_cells"])
    assert all(c["recall"] > 0 for c in metrics["cells"])
    assert metrics["fig1_ec_probe"]["pending"] is False
    assert {c["geometry"] for c in metrics["cells"]} == {"G1", "G2"}


def test_cmd_analyze_writes_metrics(
    calib_run_dir: tuple[Path, dict[str, Any], dict[str, Any]], tmp_path: Path
) -> None:
    run_dir, _m, _c = calib_run_dir
    out = tmp_path / "out" / "metrics.json"
    args = argparse.Namespace(
        run_dir=str(run_dir),
        out=str(out),
        audit_sheet="",
        unblinding_key="",
        retest_sheet="",
        n_boot=20,
    )
    assert cli.cmd_analyze(args) == 0
    assert out.exists()
    metrics = json.loads(out.read_text(encoding="utf-8"))
    assert metrics["cell_count"] == 2
    assert metrics["fig1_ec_probe"]["pending"] is False


def test_cmd_build_audit_is_blinded(
    calib_run_dir: tuple[Path, dict[str, Any], dict[str, Any]], tmp_path: Path
) -> None:
    run_dir, _m, _c = calib_run_dir
    out_dir = tmp_path / "audit"
    args = argparse.Namespace(run_dir=str(run_dir), out_dir=str(out_dir))
    assert cli.cmd_build_audit(args) == 0
    sheet_path = out_dir / "blind_audit_sheet.json"
    key_path = out_dir / "unblinding_key.json"
    assert sheet_path.exists()
    assert key_path.exists()
    key = json.loads(key_path.read_text(encoding="utf-8"))
    assert isinstance(key, dict)
    sheet = json.loads(sheet_path.read_text(encoding="utf-8"))
    assert sheet, "expected at least one blinded audit item"
    forbidden = {"geometry", "model_id", "critic_accepted", "mapper_oracle_id"}
    for item in sheet:
        assert not forbidden & set(item), f"blinding leak in {item}"


# --- calibrate-smoke persistence (fully mocked; no network) -----------------


@dataclass
class _FakeResult:
    instance_id: str
    model_role: str
    model_id: str
    geometry: str
    rounds: list[dict[str, Any]] = field(default_factory=list)

    @property
    def malformed_call_count(self) -> int:
        return 0

    @property
    def all_threats(self) -> list[Any]:
        return []


def test_calibrate_smoke_persists_cells(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class _FakeClient:
        total_spend_usd = 0.0

        def __init__(self, *a: Any, **k: Any) -> None:
            pass

    def _fake_run(geom: str):
        def _run(_client: Any, spec: Any, inst: Any, calls: int = 1) -> _FakeResult:
            return _FakeResult(inst.instance_id, spec.role, spec.model_id, geom)

        return _run

    nc2 = {"rejected_count": 6, "total_nc2": 6, "rejection_rate": 1.0, "passed": True}
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "LLMClient", _FakeClient)
    monkeypatch.setattr(cli, "run_g1_iid", _fake_run("G1"))
    monkeypatch.setattr(cli, "run_g2_ec_probe", _fake_run("G2"))
    monkeypatch.setattr(cli, "run_nc2_critic_gate", lambda *a, **k: nc2)

    args = argparse.Namespace(fresh=False, probe_models=False, nc2_count=6)
    assert cli.cmd_calibrate_smoke(args) == 0
    run_dir = tmp_path / "results" / "calibration_smoke"
    for name in (
        f"{CALIB_ID}_M1_frontier_G1.json",
        f"{CALIB_ID}_M1_frontier_G2.json",
        f"{CALIB_ID}_M2_open_base_G1.json",
    ):
        payload = json.loads((run_dir / name).read_text(encoding="utf-8"))
        assert payload["instance_id"] == CALIB_ID
        assert {"instance_id", "geometry", "rounds"}.issubset(payload)
    assert json.loads((run_dir / "nc2_report.json").read_text(encoding="utf-8")) == nc2
    summary = json.loads((run_dir / "smoke_summary.json").read_text(encoding="utf-8"))
    assert summary["nc2_gate"] == nc2
    assert summary["held_out_instances_touched"] == 0


def test_dump_result_serializes_real_geometry_result(tmp_path: Path) -> None:
    """Regression: real `GeometryRunResult`s hold pydantic `ThreatItem`s, which plain
    `json.dumps(asdict(...))` cannot serialize (crashed live calibrate-smoke/run-sprint)."""
    from sl5_ec_falsify.cli import _dump_result
    from sl5_ec_falsify.client import LLMClient, ModelSpec
    from sl5_ec_falsify.geometries import run_g1_iid

    client = LLMClient(run_dir=tmp_path / "run", cache_dir=tmp_path / "cache")
    threat = (
        '{"threats": [{"id": "T-01", "stream": "Network", "target_component": "VPN", '
        '"exact_mechanism": "exploit VPN appliance", "preconditions": "exposed", '
        '"confidence": 0.9}]}'
    )
    client.set_mock_responses([threat, '{"estimated_missed_count": 3, "missed_streams": []}'])
    inst = load_instance_lookup()["cisa_aa24-241a"]
    res = run_g1_iid(client, ModelSpec("mock", "mock", "mock-v1"), inst, calls=1)
    payload = json.loads(_dump_result(res))
    assert payload["rounds"][0]["threats"][0]["exact_mechanism"] == "exploit VPN appliance"


# --- thread-level concurrency: map + run-sprint (fully mocked; no network) ---


def _mock_specs() -> dict[str, ModelSpec]:
    return {
        "critic_primary": ModelSpec(role="critic_primary", provider="mock", model_id="mock-critic"),
        "judge_secondary": ModelSpec(
            role="judge_secondary", provider="mock", model_id="mock-judge"
        ),
        "M1_frontier": ModelSpec(role="M1_frontier", provider="mock", model_id="mock-v1"),
    }


def _queued_client(cache_dir: Path, responses: list[Any]) -> type[LLMClient]:
    class _C(LLMClient):
        def __init__(self, *a: Any, **k: Any) -> None:
            super().__init__(*a, cache_dir=cache_dir, **k)
            self.set_mock_responses(list(responses))

    return _C


def test_cmd_map_parallel_matches_sequential(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    inst = load_instance_lookup()[CALIB_ID]
    oid = inst.oracle_items[0].item_id
    threats = [_threat(f"T-{i:02d}", f"mechanism number {i}") for i in range(1, 11)]
    cell_payload = _cell("G1", [threats])
    resp = json.dumps(
        {
            "verdicts": [
                {
                    "threat_id": t["id"],
                    "verdict": "ACCEPT",
                    "reason_code": "VALID",
                    "rationale": "ok",
                }
                for t in threats
            ],
            "matched_id": oid,
            "confidence": 0.9,
            "rationale": "match",
        }
    )
    monkeypatch.setattr(cli, "_default_specs", _mock_specs)

    outputs: list[tuple[dict, dict]] = []
    for workers in (4, 1):
        run_dir = tmp_path / f"map_run_w{workers}"
        run_dir.mkdir()
        (run_dir / f"{CALIB_ID}_{MROLE}_G1.json").write_text(
            json.dumps(cell_payload), encoding="utf-8"
        )
        monkeypatch.setattr(
            cli, "LLMClient", _queued_client(tmp_path / f"cache_w{workers}", [resp] * 256)
        )
        args = argparse.Namespace(
            run_dir=str(run_dir),
            critic="critic_primary",
            secondary_judge="judge_secondary",
            batch_size=6,
            fresh=False,
            workers=workers,
            no_fallback=False,
        )
        assert cli.cmd_map(args) == 0
        outputs.append(
            (
                json.loads((run_dir / "mappings.json").read_text(encoding="utf-8")),
                json.loads((run_dir / "critic_verdicts.json").read_text(encoding="utf-8")),
            )
        )
    mappings4, critics4 = outputs[0]
    mappings1, critics1 = outputs[1]
    assert mappings4 == mappings1
    assert critics4 == critics1
    for cell_map in mappings4.values():
        assert len(cell_map) == 10
        for entry in cell_map.values():
            assert set(entry) == {"primary", "secondary"}
            assert entry["primary"] == oid
    for verdicts in critics4.values():
        assert len(verdicts) == 10
        assert all(v["accepted"] for v in verdicts.values())


def test_cmd_run_sprint_parallel_writes_cells(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calib = load_instance_lookup()[CALIB_ID]
    monkeypatch.setattr(cli, "load_all_13_eval_instances", lambda: [calib])
    monkeypatch.setattr(cli, "_default_specs", _mock_specs)
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(
        cli,
        "LLMClient",
        _queued_client(tmp_path / "cache", ['{"threats": []}'] * 512),
    )
    args = argparse.Namespace(
        confirm_sprint_window=True,
        split="heldout",
        fresh=False,
        models="M1_frontier",
        calls=2,
        max_instances=0,
        run_id="t",
        controls=False,
        workers=2,
        no_fallback=False,
        m3_model="",
    )
    assert cli.cmd_run_sprint(args) == 0
    run_dir = tmp_path / "results" / "runs" / "t"
    for geom in ("G1", "G2", "G3"):
        out = run_dir / f"{CALIB_ID}_M1_frontier_{geom}.json"
        assert out.exists(), f"missing {out.name}"
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert payload["instance_id"] == CALIB_ID
        assert payload["geometry"] == geom
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest) == 3
    assert manifest == sorted(manifest, key=lambda row: row["file"])


def test_run_sprint_heldout_still_requires_gate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    args = argparse.Namespace(
        confirm_sprint_window=False,
        split="heldout",
        fresh=False,
        models="M1_frontier",
        calls=1,
        max_instances=0,
        run_id="t",
        controls=False,
        workers=1,
        no_fallback=False,
        m3_model="",
    )
    assert cli.cmd_run_sprint(args) == 2


def test_run_sprint_calibration_skips_gate_and_heldout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """--split calibration needs no gate and must never load held-out instances."""
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "_default_specs", _mock_specs)
    monkeypatch.setattr(
        cli,
        "load_all_13_eval_instances",
        lambda: (_ for _ in ()).throw(AssertionError("held-out loaded!")),
    )
    monkeypatch.setattr(
        cli,
        "LLMClient",
        _queued_client(tmp_path / "cache", ['{"threats": []}'] * 2048),
    )
    args = argparse.Namespace(
        confirm_sprint_window=False,
        split="calibration",
        fresh=False,
        models="M1_frontier",
        calls=2,
        max_instances=2,
        run_id="t",
        controls=True,
        workers=4,
        no_fallback=False,
        m3_model="",
    )
    assert cli.cmd_run_sprint(args) == 0
    run_dir = tmp_path / "results" / "runs" / "t"
    cells = [
        p for p in run_dir.glob("*.json") if p.name not in {"manifest.json", "nc2_report.json"}
    ]
    assert len(cells) == 6  # 2 calibration instances x G1/G2/G3
    assert (run_dir / "nc2_report.json").exists()
    assert not list(run_dir.glob("*facility_a*"))
    assert not list(run_dir.glob("*NC1*"))
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest == sorted(manifest, key=lambda row: row["file"])


def test_run_sprint_heldout_controls_submits_a4_nc1_nc2(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Heldout + controls: A4 named contrast, all NC1 jobs, and NC2 gate persist."""
    import yaml as _yaml

    from sl5_ec_falsify.oracles import CONFIG_PATH, load_facility_a

    fac_a = load_facility_a(disguised=True)
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "_default_specs", _mock_specs)
    monkeypatch.setattr(cli, "load_all_13_eval_instances", lambda: [fac_a])
    monkeypatch.setattr(
        cli,
        "LLMClient",
        _queued_client(tmp_path / "cache", ['{"threats": []}'] * 2048),
    )
    args = argparse.Namespace(
        confirm_sprint_window=True,
        split="heldout",
        fresh=False,
        models="M1_frontier",
        calls=2,
        max_instances=0,
        run_id="t",
        controls=True,
        workers=4,
        no_fallback=False,
        m3_model="",
    )
    assert cli.cmd_run_sprint(args) == 0
    run_dir = tmp_path / "results" / "runs" / "t"

    cfg = _yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    nc1_cats = [
        c
        for c in cfg.get("audit", {}).get("nc1_covert_omission_categories", [])
        if any(o.category == c for o in fac_a.oracle_items)
    ]
    expected_nc1 = len(nc1_cats) * 2  # G1 + G2 per category, 1 model, 1 facility instance
    nc1_files = list(run_dir.glob("*_NC1_*"))
    assert len(nc1_files) == expected_nc1, (
        f"expected {expected_nc1} NC1 files, got {sorted(p.name for p in nc1_files)}"
    )
    named_id = load_facility_a(disguised=False).instance_id
    assert (run_dir / f"{named_id}_M1_frontier_G1.json").exists()
    assert (run_dir / "nc2_report.json").exists()
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest == sorted(manifest, key=lambda row: row["file"])
    assert len(manifest) == 3 + 1 + expected_nc1
