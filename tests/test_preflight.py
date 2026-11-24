"""Pre-sprint preflight checks for configs, public datasets, and privacy guards."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from pathlib import Path

import yaml

import sl5_ec_falsify

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "experiment.yaml"
FORBIDDEN_PATH = ROOT / "configs" / "forbidden_terms.txt"
DATA_RAW = ROOT / "data" / "raw"


def test_package_placeholder_imports_cleanly() -> None:
    assert sl5_ec_falsify.__version__ == "0.1.0"


def test_experiment_config_invariants() -> None:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))

    assert cfg["project"]["id"] == "SL5-EC-FALSIFY-2026"
    assert 0.0 < cfg["budget"]["hard_cap"] <= cfg["budget"]["sprint_ceiling"] <= 100.0

    # Verify exact 13-instance design
    inst = cfg["instances"]
    assert (
        inst["facility_a_disguised_sl5"]
        + inst["facility_b_rand_sl3_counterfactual"]
        + inst["cisa_2026_post_cutoff"]
        == inst["total"]
        == 13
    )

    # Verify strict 10-call compute matching across G1, G2, G3
    for geom_key in ("G1", "G2", "G3"):
        assert cfg["geometries"][geom_key]["calls_per_cell"] == 10
    assert len(cfg["geometries"]["G3"]["lenses"]) == 5

    # Verify round-stratified blind human audit sums to n=200
    audit = cfg["audit"]
    assert sum(audit["strata"].values()) == audit["human_blind_total_n"] == 200
    assert audit["intrarater_retest_n"] == 50
    assert audit["min_nc2_impossible_rejection_rate"] >= 0.90

    # Verify primary 2026 post-cutoff CISA pair is present
    primary_cisa = [c["id"] for c in cfg["cisa_corpus"] if c["split"] == "post_cutoff_primary"]
    assert primary_cisa == ["aa26-281a", "aa26-204a"]


def test_forbidden_terms_list_nonempty() -> None:
    terms = [
        line.strip()
        for line in FORBIDDEN_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert len(terms) >= 20
    assert "SL5" in terms
    assert "RAND" in terms


def test_privacy_gitignore_and_no_tracked_research() -> None:
    gitignore_lines = {
        line.strip()
        for line in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    assert ".env" in gitignore_lines
    assert "research/" in gitignore_lines

    if (ROOT / ".git").exists():
        proc = subprocess.run(
            ["git", "ls-files", ".env", "research/", "data/private/"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.stdout.strip() == ""


def test_public_datasets_and_checksums_if_archived() -> None:
    sl5_path = DATA_RAW / "sl5-profile.json"
    if not sl5_path.exists():
        return

    sl5 = json.loads(sl5_path.read_text(encoding="utf-8"))
    controls = [
        cid
        for imp in sl5["profile"]["imports"]
        for inc in imp.get("include-controls", [])
        for cid in inc.get("with-ids", [])
    ]
    assert len(controls) == 60
    assert "sr-13" in controls

    rand_csv = DATA_RAW / "rand_38_vectors.csv"
    assert rand_csv.exists()
    with rand_csv.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 38
    pending = [r["vector_id"] for r in rows if r["source_status"] == "PENDING_RAND_APPENDIX_A"]
    assert pending == []
    assert len({r["category"] for r in rows}) == 9

    manifest = DATA_RAW / "checksums.sha256"
    assert manifest.exists()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split(None, 1)
        target = ROOT / rel.strip()
        assert target.exists(), f"Missing archived file: {rel}"
        assert hashlib.sha256(target.read_bytes()).hexdigest() == digest
