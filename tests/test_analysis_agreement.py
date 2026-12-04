"""Agreement statistics and control-status reporting in `analysis`."""

from __future__ import annotations

import pytest

from sl5_ec_falsify.analysis import _build_table2_controls, _dual_judge_agreement


def test_dual_judge_agreement_scores_oracle_ids_not_presence() -> None:
    # Both judges always map *something*, but never the same ID: presence-only
    # agreement would be perfect; ID agreement must be zero.
    primary = ["T1190", "T1133", "T1078", "T1059"]
    secondary = ["T1133", "T1078", "T1059", "T1190"]
    res = _dual_judge_agreement(primary, secondary)
    assert res["exact_agreement"] == 0.0
    assert res["cohen_kappa"] < 0.0
    assert res["fleiss_kappa"] < 0.0


def test_dual_judge_agreement_perfect_and_null_category() -> None:
    labels = ["T1190", "NONE", "T1078", "NONE"]
    res = _dual_judge_agreement(labels, list(labels))
    assert res["exact_agreement"] == 1.0
    assert res["cohen_kappa"] == pytest.approx(1.0)
    assert res["fleiss_kappa"] == pytest.approx(1.0)
    assert _dual_judge_agreement(["T1190"], ["T1190"])["cohen_kappa"] is None


def test_failed_controls_report_fail_not_pending() -> None:
    audit = {
        "available": True,
        "pi_hat": 0.5,
        "pi_lcl": 0.3,
        "mapper_kappa": 0.2,
        "intrarater_kappa": None,
    }
    rows = _build_table2_controls(audit, {"rejection_rate": 0.5, "passed": False})
    status = {r["metric"].split(" ")[0]: r["status"] for r in rows}
    assert status == {"NC2": "FAIL", "Blind": "FAIL", "Mapper": "FAIL", "24h": "PENDING"}
    unmeasured = _build_table2_controls({**audit, "available": False, "mapper_kappa": None}, None)
    assert {r["status"] for r in unmeasured} == {"PENDING"}
