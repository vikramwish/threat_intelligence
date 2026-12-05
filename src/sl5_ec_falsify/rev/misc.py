"""Provenance facts read from ledgers, git and existing summaries (dates, counts, disclosures)."""

from __future__ import annotations

import json
import re
import subprocess
from collections import Counter
from typing import Any

import numpy as np

from sl5_ec_falsify.estimators import cohen_kappa
from sl5_ec_falsify.rev.data import ROOT, RUNS, dev_instances, family_of, iter_cell_files
from sl5_ec_falsify.rev.facts import Facts

MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


def _date(iso: str) -> str:
    y, m, d = iso[:10].split("-")
    return f"{int(d)} {MONTHS[int(m) - 1]} {y}"


def _utc(iso: str) -> str:
    return f"{_date(iso)}, {iso[11:16]} UTC"


def ledger_span(run: str, pred: Any = None) -> dict[str, Any]:
    path = RUNS / run / "ledger.jsonl"
    if not path.exists():
        return {}
    ts, invalid_gen, gen = [], 0, 0
    for line in path.read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        if pred and not pred(e):
            continue
        ts.append(e["timestamp_utc"])
        if str(e.get("role", "")).startswith("M"):
            gen += 1
            invalid_gen += int(not e.get("valid_json", True))
    return (
        {
            "first": min(ts),
            "last": max(ts),
            "n": len(ts),
            "generator_calls": gen,
            "generator_invalid": invalid_gen,
        }
        if ts
        else {}
    )


def _git_commit_time(pattern: str) -> tuple[str, str]:
    """First commit (hash, UTC ISO time) whose diff added `pattern` to decisions.md."""
    proc = subprocess.run(
        ["git", "log", "--reverse", "--format=%h %cI", "-S", pattern, "--", "decisions.md"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    line = proc.stdout.strip().splitlines()[0] if proc.stdout.strip() else ""
    if not line:
        return "", ""
    sha, when = line.split()
    from datetime import UTC, datetime

    return sha, datetime.fromisoformat(when).astimezone(UTC).isoformat()


def mapper_kappa_by_family() -> dict[str, dict[str, float]]:
    """Cohen's kappa between the two legacy LLM mappers on primary development cells."""
    m = json.loads((RUNS / "sprint_main" / "mappings.json").read_text(encoding="utf-8"))
    by: dict[str, tuple[list[str], list[str]]] = {}
    for ck, v in m.items():
        inst = ck.split(":")[0]
        fam = family_of(inst)
        if fam == "control" or "NC1" in ck:
            continue
        a, b = by.setdefault(fam, ([], []))
        a2, b2 = by.setdefault("all", ([], []))
        for x in v.values():
            if isinstance(x, dict):
                la, lb = str(x.get("primary") or "NONE"), str(x.get("secondary") or "NONE")
                a.append(la), b.append(lb), a2.append(la), b2.append(lb)
    return {
        f: {"kappa": float(cohen_kappa(np.array(a), np.array(b))), "n": len(a)}
        for f, (a, b) in by.items()
    }


def build_misc(  # noqa: C901
    source_file: str = "results/summary/rev_misc.json",
) -> tuple[dict[str, Any], Facts]:
    facts = Facts(source_file)
    out: dict[str, Any] = {}
    first = ledger_span("sprint_heldout_20261124")
    gen1 = ledger_span("sprint_heldout_20261124", lambda e: str(e.get("role", "")).startswith("M"))
    judge1 = ledger_span(
        "sprint_heldout_20261124",
        lambda e: not str(e.get("role", "")).startswith("M") and e["call_tag"].startswith("cisa"),
    )
    regen = ledger_span("sprint_main", lambda e: str(e.get("role", "")).startswith("M"))
    out["timeline"] = {
        "first_run": first,
        "first_generation": gen1,
        "first_cisa_scoring": judge1,
        "regeneration": regen,
    }
    facts.text("date_first_run", "RvDateFirstRun", _date(gen1["first"]))
    facts.text("date_first_scoring_end", "RvTimeFirstCISAScoringEnd", _utc(judge1["last"]))
    facts.text("date_regen", "RvDateRegen", _date(regen["first"]))
    facts.num("regen_generator_calls", "RvRegenGeneratorCalls", regen["generator_calls"])
    snap = sorted((RUNS / "sprint_heldout_20261124" / "provenance").glob("2026*"))
    changed = None
    prev = None
    for d in snap:  # first snapshot whose geometries.py differs from its predecessor
        import hashlib
        import tarfile

        with tarfile.open(d / "code_snapshot.tgz") as tf:
            member = next((m for m in tf.getmembers() if m.name.endswith("/geometries.py")), None)
            digest = hashlib.sha256(tf.extractfile(member).read()).hexdigest() if member else None
        if prev is not None and digest != prev and changed is None:
            changed = d.name
        prev = digest
    out["prompt_change_snapshot"] = changed
    if changed:
        iso = f"{changed[:4]}-{changed[4:6]}-{changed[6:8]}T{changed[9:11]}:{changed[11:13]}:00"
        facts.text("time_prompt_change_snapshot", "RvTimePromptChangeSnapshot", _utc(iso))
    sha, when = _git_commit_time("E1 (Strong passive baselines)")
    out["rules_commit"] = {"sha": sha, "time_utc": when}
    if sha:
        facts.text("rules_commit", "RvRulesCommit", sha)
        facts.text("rules_commit_time", "RvRulesCommitTime", _utc(when))
    last = max(
        (
            ledger_span(r).get("last", "")
            for r in ("exp_e1", "exp_e2", "exp_e3", "exp_e5b", "exp_e5c", "exp_e9")
        ),
        default="",
    )
    if last:
        facts.text("date_last_legacy_run", "RvDateLastLegacyRun", _date(last))
    proc = subprocess.run(
        ["git", "log", "--reverse", "--format=%cI", "--", "src/sl5_ec_falsify/geometries.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.stdout.strip():
        from datetime import UTC, datetime

        first_code = datetime.fromisoformat(proc.stdout.strip().splitlines()[0]).astimezone(UTC)
        facts.text("date_code_in_git", "RvDateCodeInGit", _date(first_code.isoformat()))
    for run, tag in (
        ("exp_e1", "EOne"),
        ("exp_e2", "ETwo"),
        ("exp_e3", "EThree"),
        ("exp_e4", "EFour"),
    ):
        span = ledger_span(run)
        out[run] = span
        if span:
            facts.text(f"{run}_start", f"Rv{tag}Start", _utc(span["first"]))
    e4_cells = 0
    e4 = json.loads((ROOT / "results" / "summary" / "e4_cisa_prior.json").read_text("utf-8"))
    e4_cells = len(e4["rows"])
    facts.num("e4_cells", "RvEFourCells", e4_cells)
    facts.num("e4_calls_kept", "RvEFourCallsKept", sum(int(r["valid_calls"]) for r in e4["rows"]))
    facts.num("e4_calls_ledger", "RvEFourCallsLedger", out["exp_e4"]["n"])
    for r in e4["rows"]:
        m = "MOne" if r["model_role"].startswith("M1") else "MTwo"
        adv = "LB" if "204a" in r["instance_id"] else "FX"
        facts.pct(f"e4_prior_{adv}_{m}".lower(), f"RvEFourPrior{adv}{m}", r["prior_only_recall"])
    out["e4_rows"] = e4["rows"]
    # F20: invalid generator responses that were re-requested
    inv_rounds = sum(
        1
        for _, c in iter_cell_files(RUNS / "sprint_heldout_20261124")
        for r in c["rounds"]
        if not r.get("valid_json")
    )
    facts.num("orig_invalid_rounds", "RvOrigInvalidRounds", inv_rounds)
    facts.num(
        "orig_invalid_generator_responses", "RvOrigInvalidGenResponses", first["generator_invalid"]
    )
    kept_invalid = sum(
        1
        for run in ("sprint_main", "exp_e1", "exp_e2", "exp_e3")
        for _, c in iter_cell_files(RUNS / run)
        for r in c["rounds"]
        if not r.get("valid_json")
    )
    facts.num("dev_invalid_rounds_kept", "RvDevInvalidRoundsKept", kept_invalid)
    ln_dir = RUNS / "dev_lenses_neutral"
    if ln_dir.exists():
        ln_rounds = [r for _, c in iter_cell_files(ln_dir) for r in c["rounds"]]
        facts.num("lenses_neutral_rounds", "RvLensesNeutralRounds", len(ln_rounds))
        facts.num(
            "lenses_neutral_invalid_rounds",
            "RvLensesNeutralInvalidRounds",
            sum(1 for r in ln_rounds if not r.get("valid_json")),
        )
    # F04: redaction markers in the development CISA prompts
    for iid, tag in (("cisa_aa26-204a", "LB"), ("cisa_aa26-281a", "FX")):
        n = len(re.findall(r"\[TECHNIQUE_REDACTED\]", dev_instances()[iid].spec_text))
        facts.num(f"redaction_markers_{tag}".lower(), f"RvRedactionMarkers{tag}", n)
        facts.num(f"s_true_{tag}".lower(), f"RvSTrue{tag}", len(dev_instances()[iid].oracle_items))
    # G6: legacy mapper agreement by family
    kap = mapper_kappa_by_family()
    out["legacy_mapper_kappa"] = kap
    for fam, tag in (
        ("all", "All"),
        ("CISA", "CISA"),
        ("SL5-Disg", "SLFive"),
        ("RAND-SL3", "RAND"),
    ):
        facts.num(
            f"legacy_kappa_{tag}".lower(),
            f"RvLegacyKappa{tag}",
            kap[fam]["kappa"],
            d=3,
            n=kap[fam]["n"],
        )
    # Fallback models that answered generator calls in the first run (F19)
    fb = Counter()
    for line in (RUNS / "sprint_heldout_20261124" / "ledger.jsonl").read_text("utf-8").splitlines():
        e = json.loads(line)
        if str(e["role"]).startswith("M") and e["model_id"] != e["requested_model_id"]:
            fb[e["model_id"]] += 1
    facts.num("orig_fallback_generator_calls", "RvOrigFallbackGenCalls", sum(fb.values()))
    # Human validation gates: sheet sizes and how many rows carry a human label (never imputed)
    import csv

    audit = ROOT / "results" / "audit"
    gates = {}
    for gate, col, tag in (
        ("h1", "human_oracle_id", "HOne"),
        ("h2", "human_label", "HTwo"),
        ("h3", "human_label", "HThree"),
    ):
        path = audit / f"labels_{gate}.csv"
        rows = list(csv.DictReader(path.open(encoding="utf-8"))) if path.exists() else []
        coded = sum(1 for r in rows if str(r.get(col) or "").strip())
        gates[gate] = {"n": len(rows), "coded": coded}
        facts.num(f"{gate}_n", f"Rv{tag}N", len(rows))
        facts.num(f"{gate}_coded", f"Rv{tag}Coded", coded)
    h4 = audit / "labels_h4.csv"
    h4_rows = list(csv.DictReader(h4.open(encoding="utf-8"))) if h4.exists() else []
    gates["h4"] = {
        "n": len(h4_rows),
        "coded": sum(1 for r in h4_rows if str(r.get("human_label") or "").strip()),
    }
    facts.num("h4_coded", "RvHFourCoded", gates["h4"]["coded"])
    out["human_gates"] = gates
    facts.text(
        "human_validation_status",
        "RvHumanValidationStatus",
        "pending" if all(g["coded"] == 0 for g in gates.values()) else "partly coded",
    )
    # Theory constants (Corollary 1 and Proposition 1) computed, not typed
    from sl5_ec_falsify.estimators import min_passive_calls_for_power, passive_detection_floor

    words = {0.20: "Twenty", 0.10: "Ten", 0.05: "Five", 0.02: "Two", 0.01: "One"}
    out["theory"] = {"min_calls": {}, "floor": {}}
    for eta, w in words.items():
        t_min = int(min_passive_calls_for_power(eta, alpha=0.05, beta=0.80))
        out["theory"]["min_calls"][str(eta)] = t_min
        facts.num(f"theory_min_calls_eta_{w}".lower(), f"RvTheoryMinCallsEta{w}", t_min)
    for t, w in ((5, "Five"), (10, "Ten"), (20, "Twenty"), (40, "Forty")):
        eps = float(passive_detection_floor(t, delta=0.05))
        out["theory"]["floor"][str(t)] = eps
        facts.num(f"theory_floor_t_{w}".lower(), f"RvTheoryFloorT{w}", eps, d=2)
    facts.pct("theory_floor_ten_pct", "RvTheoryFloorTenPct", out["theory"]["floor"]["10"], d=0)
    facts.num("theory_floor_ten_exact", "RvTheoryFloorTenExact", out["theory"]["floor"]["10"], d=3)
    inst = dev_instances()
    facts.num("s_true_sl5", "RvSTrueSLFive", len(inst["facility_a_disguised"].oracle_items))
    facts.num("s_true_rand", "RvSTrueRAND", len(inst["facility_b_01"].oracle_items))
    facts.num(
        "rand_controls_per_bundle",
        "RvRANDControlsPerBundle",
        len(inst["facility_b_01"].metadata["control_ids"]),
    )
    facts.num("rand_bundles", "RvRANDBundles", sum(1 for i in inst if i.startswith("facility_b_")))
    out["facts"] = facts.rows
    return out, facts
