"""Archive public datasets and build the RAND-38 reference table (pre-sprint prep).

Strictly public, official datasets only:
  - SL5 Standard v0.1.3 OSCAL profile (`sl5-profile.json`)
  - RAND RR-A4704-1 SL3 control-threat matrix (`rand-sl3-controls-data.js`)
  - RAND RR-A2849-1 38-vector table (`rand_38_vectors.csv`; 31 official + 7 OC4/OC5 slots)
  - 8 official CISA Joint Cybersecurity Advisories (`data/raw/cisa/*.html`)

Zero sprint experiment, estimator, or model-inference code lives in this script.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path

import httpx
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "experiment.yaml"
DATA_RAW = ROOT / "data" / "raw"
CISA_DIR = DATA_RAW / "cisa"
RESEARCH_DIR = ROOT / "research"

EXPECTED_TOTAL_MWAVS = 38
LEGACY_CONFIGS = (
    ROOT / "configs" / "sprint_budget.yaml",
    ROOT / "configs" / "cisa_corpus.yaml",
)
CSV_COLUMNS = [
    "vector_id",
    "source_status",
    "sl3_control_count",
    "category",
    "short_name",
    "notes",
]


def parse_rand_js(js_path: Path) -> dict:
    """Parse RAND's `const sl3ControlsData = {...};` file into a Python dict."""
    raw = js_path.read_text(encoding="utf-8").strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"Could not locate JSON object inside {js_path}")
    return json.loads(raw[start : end + 1])


def sync_local_public_files() -> None:
    """Copy already-downloaded public SL5 and RAND files into `data/raw/`."""
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    for filename in ("sl5-profile.json", "rand-sl3-controls-data.js"):
        src = RESEARCH_DIR / filename
        dst = DATA_RAW / filename
        if not dst.exists() and src.exists():
            shutil.copy2(src, dst)
            print(f"  [COPIED] {filename} -> data/raw/{filename}")
        elif dst.exists():
            print(f"  [OK]     data/raw/{filename} already present")
        else:
            raise FileNotFoundError(f"Missing required public file: {src} or {dst}")


def load_existing_manual_rows(csv_path: Path) -> dict[str, dict[str, str]]:
    """Preserve any user-transcribed RAND Appendix A rows across re-runs."""
    preserved: dict[str, dict[str, str]] = {}
    if not csv_path.exists():
        return preserved
    with csv_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            vid = row.get("vector_id", "").strip()
            status = row.get("source_status", "").strip()
            if vid and status not in {"", "PENDING_RAND_APPENDIX_A"}:
                preserved[vid] = row
    return preserved


def build_rand_38_csv() -> tuple[int, int]:
    """Generate `data/raw/rand_38_vectors.csv` (31 official + 7 OC4/OC5 slots)."""
    js_path = DATA_RAW / "rand-sl3-controls-data.js"
    csv_path = DATA_RAW / "rand_38_vectors.csv"

    data = parse_rand_js(js_path)
    counts: Counter[str] = Counter()
    for control in data["controls"]:
        for threat_id in control.get("applicable_threats", []):
            counts[threat_id] += 1

    official = {item["id"]: item for item in data["threats_info"]["threats"]}
    preserved = load_existing_manual_rows(csv_path)

    rows: list[dict[str, str | int]] = []
    ready_count = 0
    pending_count = 0

    for idx in range(1, EXPECTED_TOTAL_MWAVS + 1):
        vid = f"MWAV-{idx:02d}"
        if vid in official:
            item = official[vid]
            rows.append(
                {
                    "vector_id": vid,
                    "source_status": "OFFICIAL_RAND_SL3_JS",
                    "sl3_control_count": counts[vid],
                    "category": item["category"],
                    "short_name": item["name"],
                    "notes": "Verified from RAND RR-A4704-1 (2026-06-03)",
                }
            )
            ready_count += 1
        elif vid in preserved:
            rows.append(preserved[vid])
            ready_count += 1
        else:
            rows.append(
                {
                    "vector_id": vid,
                    "source_status": "PENDING_RAND_APPENDIX_A",
                    "sl3_control_count": 0,
                    "category": "TODO_TRANSCRIBE_FROM_RAND_RRA2849_1",
                    "short_name": "TODO_TRANSCRIBE_FROM_RAND_RRA2849_1",
                    "notes": (
                        "OC4/OC5-only vector omitted from SL3 JS; transcribe from "
                        "RAND RR-A2849-1 Appendix A in browser and set status to "
                        "MANUAL_RAND_APPENDIX_A."
                    ),
                }
            )
            pending_count += 1

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"  [BUILT]  data/raw/rand_38_vectors.csv ({ready_count}/38 ready, {pending_count} pending)"
    )
    return ready_count, pending_count


def archive_cisa_advisories(config: dict, force: bool = False) -> None:
    """Download verbatim HTML snapshots for all 8 public CISA advisories."""
    CISA_DIR.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "SL5-EC-Falsify-Research-Archiver/0.1 (public academic benchmark)"}

    with httpx.Client(timeout=30.0, follow_redirects=True, headers=headers) as client:
        for entry in config["cisa_corpus"]:
            adv_id = entry["id"]
            dst = ROOT / entry["local_snapshot"]
            if dst.exists() and not force:
                html = dst.read_text(encoding="utf-8", errors="replace")
                status = "CACHED"
            else:
                response = client.get(entry["url"])
                response.raise_for_status()
                html = response.text
                dst.write_text(html, encoding="utf-8")
                status = "SAVED "

            t_codes = sorted(set(re.findall(r"\bT1\d{3}(?:\.\d{3})?\b", html)))
            expected = entry["expected_attack_codes"]
            print(
                f"  [{status}] {adv_id:<9} | {entry['split']:<22} | "
                f"{len(html):>7,} bytes | T-codes found: {len(t_codes):>2} (expected ~{expected})"
            )


def write_sha256_manifest() -> Path:
    """Write deterministic SHA-256 checksums for archived public files."""
    manifest_path = DATA_RAW / "checksums.sha256"
    targets = sorted(
        path
        for path in DATA_RAW.rglob("*")
        if path.is_file() and path.name not in {"checksums.sha256", "rand_38_vectors.csv"}
    )
    lines = []
    for path in targets:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        rel = path.relative_to(ROOT).as_posix()
        lines.append(f"{digest}  {rel}")
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  [HASHED] data/raw/checksums.sha256 ({len(lines)} public files)")
    return manifest_path


def cleanup_legacy_configs() -> None:
    """Remove superseded duplicate YAML configs replaced by `configs/experiment.yaml`."""
    for legacy in LEGACY_CONFIGS:
        if legacy.exists():
            legacy.unlink()
            print(f"  [CLEAN]  Removed redundant {legacy.relative_to(ROOT)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Archive public datasets for SL5-EC-Falsify.")
    parser.add_argument("--force", action="store_true", help="Re-download existing CISA HTMLs.")
    args = parser.parse_args()

    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))

    print("=== SL5-EC-FALSIFY: Public Data Archiver (Pre-Sprint Prep) ===")
    cleanup_legacy_configs()
    sync_local_public_files()
    build_rand_38_csv()
    archive_cisa_advisories(config, force=args.force)
    write_sha256_manifest()
    print("=== Done. All public inputs are archived in data/raw/. ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
