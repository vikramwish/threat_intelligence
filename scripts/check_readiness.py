"""Human-readable Pre-Sprint Launch Readiness Dashboard (`SL5-EC-FALSIFY-2026`).

Verifies every dependency, public dataset, local Ollama model, live API quota
(OpenRouter + Adaption Labs), git privacy boundary, and preregistration gate
BEFORE Friday, Dec 4, 2026 — without ever printing or logging secret values.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import httpx
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "experiment.yaml"
DATA_RAW = ROOT / "data" / "raw"
RESEARCH_PREREG = ROOT / "research" / "preregistration"
HYP_SKILL_SCRIPTS = Path.home() / ".agents" / "skills" / "hypothesis-generation" / "scripts"

REQUIRED_MODULES = (
    "adaption",
    "bs4",
    "dotenv",
    "httpx",
    "lxml",
    "matplotlib",
    "numpy",
    "pandas",
    "pydantic",
    "scipy",
    "seaborn",
    "sklearn",
    "tenacity",
    "yaml",
)
REQUIRED_BINARIES = ("uv", "git", "gh", "ollama", "pdflatex")


@dataclass
class CheckItem:
    section: str
    name: str
    status: str  # PASS | WARN | FAIL
    detail: str


def record(items: list[CheckItem], section: str, name: str, status: str, detail: str) -> None:
    items.append(CheckItem(section=section, name=name, status=status, detail=detail))


def check_toolchain(items: list[CheckItem]) -> None:
    sec = "1. Toolchain & Python"
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_ok = sys.version_info.major == 3 and sys.version_info.minor == 13
    record(items, sec, "Python version", "PASS" if py_ok else "WARN", f"Python {py_ver}")

    missing = [mod for mod in REQUIRED_MODULES if importlib.util.find_spec(mod) is None]
    if missing:
        record(items, sec, "Python packages", "FAIL", f"Missing: {', '.join(missing)}")
    else:
        record(
            items,
            sec,
            "Python packages",
            "PASS",
            f"All {len(REQUIRED_MODULES)} packages importable (including adaption)",
        )

    for binary in REQUIRED_BINARIES:
        path = shutil.which(binary)
        status = "PASS" if path else ("WARN" if binary in {"gh", "pdflatex"} else "FAIL")
        record(items, sec, f"CLI `{binary}`", status, path or "not found in PATH")


def check_ollama(items: list[CheckItem], config: dict) -> None:
    sec = "2. Local Air-Gapped Model (M2)"
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    target = os.getenv("OLLAMA_MODEL_M2", config["models"]["M2_airgapped_static"]["local_model"])
    try:
        resp = httpx.get(f"{base_url}/api/tags", timeout=5.0)
        resp.raise_for_status()
        models = [m.get("name", "") for m in resp.json().get("models", [])]
        matched = [m for m in models if m == target or m.startswith(f"{target}:")]
        if matched:
            record(items, sec, f"Ollama `{target}`", "PASS", f"Available locally ({matched[0]})")
        else:
            avail = ", ".join(models[:6]) or "none pulled"
            record(
                items,
                sec,
                f"Ollama `{target}`",
                "WARN",
                f"Daemon up, target not pulled (found: {avail}). Run `ollama pull {target}`",
            )
    except Exception as exc:
        record(
            items,
            sec,
            "Ollama daemon",
            "WARN",
            f"Unreachable at {base_url} ({type(exc).__name__})",
        )


def check_openrouter(items: list[CheckItem], ping_apis: bool) -> None:
    sec = "3. Live APIs & Quotas"
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not key:
        record(items, sec, "OpenRouter key", "FAIL", "OPENROUTER_API_KEY unset in .env")
        return
    record(items, sec, "OpenRouter key", "PASS", f"Loaded from .env (len={len(key)}, masked)")
    if not ping_apis:
        return

    headers = {"Authorization": f"Bearer {key}"}
    try:
        with httpx.Client(timeout=15.0) as client:
            key_resp = client.get("https://openrouter.ai/api/v1/key", headers=headers)
            key_resp.raise_for_status()
            kdata = key_resp.json().get("data", {})
            is_free = kdata.get("is_free_tier", True)
            limit = kdata.get("limit")
            usage = kdata.get("usage", 0.0)
            tier_msg = (
                "FREE TIER (~50 req/day unless >=$10 lifetime credits)"
                if is_free
                else f"CREDITED TIER (~1,000 :free req/day; limit={limit}, usage=${usage:.4f})"
            )
            record(items, sec, "OpenRouter quota", "WARN" if is_free else "PASS", tier_msg)

            models_resp = client.get("https://openrouter.ai/api/v1/models", headers=headers)
            models_resp.raise_for_status()
            free_ids = [
                m["id"]
                for m in models_resp.json().get("data", [])
                if str(m.get("id", "")).endswith(":free")
            ]
            featured = [
                mid
                for mid in free_ids
                if any(k in mid.lower() for k in ("nemotron", "qwen", "gemma", "deepseek", "llama"))
            ]
            preview = ", ".join(free_ids) if len(free_ids) <= 15 else ", ".join(featured[:8])
            record(
                items,
                sec,
                "OpenRouter `:free` catalog",
                "PASS" if free_ids else "WARN",
                f"{len(free_ids)} free models live: {preview}",
            )
    except Exception as exc:
        record(items, sec, "OpenRouter live check", "FAIL", f"{type(exc).__name__}: {exc}")


def check_adaption(items: list[CheckItem], ping_apis: bool) -> None:
    sec = "3. Live APIs & Quotas"
    key = os.getenv("ADAPTION_API_KEY", "").strip()
    if not key:
        record(items, sec, "Adaption Labs key", "WARN", "ADAPTION_API_KEY unset (fallback active)")
        return
    record(items, sec, "Adaption Labs key", "PASS", f"Loaded from .env (len={len(key)}, masked)")
    if not ping_apis:
        return

    try:
        import adaption

        sdk_ver = getattr(adaption, "__version__", "unknown")
        client = adaption.Adaption(api_key=key)
        has_as = hasattr(client, "autoscientist")
        has_resp = hasattr(client, "responses")
        datasets = client.datasets.list()
        if hasattr(datasets, "data"):
            ds_count = len(datasets.data)
        elif hasattr(datasets, "items"):
            ds_count = len(datasets.items)
        else:
            ds_count = len(list(datasets)) if datasets is not None else 0
        record(
            items,
            sec,
            "Adaption Labs live auth",
            "PASS",
            f"SDK v{sdk_ver} auth OK (datasets={ds_count}, autoscientist={has_as}, "
            f"responses={has_resp})",
        )
    except Exception as exc:
        record(items, sec, "Adaption Labs live auth", "WARN", f"{type(exc).__name__}: {exc}")


def check_public_datasets(items: list[CheckItem], config: dict) -> None:
    sec = "4. Public Datasets & Checksums"
    sl5_path = DATA_RAW / "sl5-profile.json"
    if sl5_path.exists():
        sl5 = json.loads(sl5_path.read_text(encoding="utf-8"))
        ctrl_ids = [
            cid
            for imp in sl5["profile"]["imports"]
            for inc in imp.get("include-controls", [])
            for cid in inc.get("with-ids", [])
        ]
        record(
            items,
            sec,
            "SL5 v0.1.3 OSCAL profile",
            "PASS" if len(ctrl_ids) == 60 else "FAIL",
            f"{len(ctrl_ids)} controls across {len(sl5['profile']['imports'])} NIST catalogs",
        )
    else:
        record(items, sec, "SL5 v0.1.3 OSCAL profile", "FAIL", "Run `make data` first")

    rand_csv = DATA_RAW / "rand_38_vectors.csv"
    if rand_csv.exists():
        with rand_csv.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        pending = [r["vector_id"] for r in rows if r["source_status"] == "PENDING_RAND_APPENDIX_A"]
        ready = len(rows) - len(pending)
        if not pending and len(rows) == 38:
            record(items, sec, "RAND 38-vector oracle", "PASS", "38/38 vectors verified")
        else:
            record(
                items,
                sec,
                "RAND 38-vector oracle",
                "WARN",
                f"{ready}/38 ready; manually transcribe {', '.join(pending)} from RAND Appendix A",
            )
    else:
        record(items, sec, "RAND 38-vector oracle", "FAIL", "Run `make data` first")

    expected_cisa = len(config["cisa_corpus"])
    present_cisa = sum(1 for e in config["cisa_corpus"] if (ROOT / e["local_snapshot"]).exists())
    record(
        items,
        sec,
        "CISA HTML archives",
        "PASS" if present_cisa == expected_cisa else "FAIL",
        f"{present_cisa}/{expected_cisa} advisories archived verbatim",
    )

    manifest = DATA_RAW / "checksums.sha256"
    if manifest.exists():
        mismatches = 0
        checked = 0
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, rel = line.split(None, 1)
            target = ROOT / rel.strip()
            checked += 1
            if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                mismatches += 1
        record(
            items,
            sec,
            "SHA-256 integrity",
            "PASS" if mismatches == 0 and checked > 0 else "FAIL",
            f"{checked - mismatches}/{checked} checksums matched",
        )
    else:
        record(items, sec, "SHA-256 integrity", "FAIL", "Missing data/raw/checksums.sha256")


def check_privacy_and_prior_work(items: list[CheckItem]) -> None:
    sec = "5. Privacy & Prior-Work Boundary"
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    blocks_env = ".env" in gitignore
    blocks_research = "research/" in gitignore
    record(
        items,
        sec,
        ".gitignore rules",
        "PASS" if (blocks_env and blocks_research) else "FAIL",
        f".env ignored={blocks_env}, research/ ignored={blocks_research}",
    )

    if (ROOT / ".git").exists():
        proc = subprocess.run(
            ["git", "ls-files", ".env", "research/", "data/private/"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        tracked = proc.stdout.strip()
        record(
            items,
            sec,
            "Git private-file leak check",
            "PASS" if not tracked else "FAIL",
            "0 private files tracked" if not tracked else f"TRACKED: {tracked}",
        )
    else:
        record(items, sec, "Git repository", "WARN", "Git not initialized yet (`git init`)")

    src_files = sorted(p.name for p in (ROOT / "src" / "sl5_ec_falsify").glob("*.py"))
    only_init = src_files == ["__init__.py"]
    record(
        items,
        sec,
        "Pre-Dec-4 Prior-Work boundary",
        "PASS" if only_init else "WARN",
        f"src/sl5_ec_falsify contains: {', '.join(src_files)}",
    )


def check_preregistration_clis(items: list[CheckItem]) -> None:
    sec = "6. Local Preregistration Gate"
    if not RESEARCH_PREREG.exists():
        record(
            items,
            sec,
            "Preregistration folder",
            "WARN",
            "Local research/preregistration absent",
        )
        return
    if not HYP_SKILL_SCRIPTS.exists():
        record(items, sec, "hypothesis-generation CLIs", "WARN", "Skill scripts dir not found")
        return

    checks = [
        ("validate_hypothesis_schema.py", RESEARCH_PREREG / "hypothesis_record.json"),
        ("validate_prediction_matrix.py", RESEARCH_PREREG / "prediction_rival_matrix.csv"),
        ("check_falsification_controls.py", RESEARCH_PREREG / "falsification_controls.json"),
        ("check_operationalization.py", RESEARCH_PREREG / "operationalization.json"),
        ("lint_causal_claims.py", RESEARCH_PREREG / "preregistration_protocol.md"),
    ]
    failed: list[str] = []
    for script_name, target in checks:
        proc = subprocess.run(
            [sys.executable, str(HYP_SKILL_SCRIPTS / script_name), str(target)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            failed.append(script_name)
    record(
        items,
        sec,
        "Preregistration CLIs (5/5)",
        "PASS" if not failed else "FAIL",
        "All 5 validators exit 0" if not failed else f"Failed: {', '.join(failed)}",
    )


def render_dashboard(items: list[CheckItem]) -> int:
    print("\n" + "=" * 78)
    print("  SL5-EC-FALSIFY-2026  |  PRE-SPRINT LAUNCH READINESS DASHBOARD")
    print("=" * 78)
    current_section = ""
    counts = {"PASS": 0, "WARN": 0, "FAIL": 0}
    for item in items:
        counts[item.status] += 1
        if item.section != current_section:
            current_section = item.section
            print(f"\n{current_section}")
            print("-" * len(current_section))
        badge = f"[{item.status:<4}]"
        print(f"  {badge} {item.name:<30} {item.detail}")

    print("\n" + "=" * 78)
    print(f"  SUMMARY: {counts['PASS']} PASS  |  {counts['WARN']} WARN  |  {counts['FAIL']} FAIL")
    print("=" * 78 + "\n")
    return 1 if counts["FAIL"] > 0 else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify SL5-EC-Falsify pre-sprint readiness.")
    parser.add_argument(
        "--ping-apis",
        action="store_true",
        help="Run read-only live quota/auth checks against OpenRouter and Adaption Labs.",
    )
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))

    items: list[CheckItem] = []
    check_toolchain(items)
    check_ollama(items, config)
    check_openrouter(items, ping_apis=args.ping_apis)
    check_adaption(items, ping_apis=args.ping_apis)
    check_public_datasets(items, config)
    check_privacy_and_prior_work(items)
    check_preregistration_clis(items)
    return render_dashboard(items)


if __name__ == "__main__":
    raise SystemExit(main())
