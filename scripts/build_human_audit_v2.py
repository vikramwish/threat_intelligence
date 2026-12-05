"""Blinded human audit generator, interactive CLI coder, and scorer for H1-H4 (WS4).

Tasks:
  - H1 (`labels_h1.csv`, n=80): Blinded oracle-ID assignment to validate GLM-5.3-Flash
    primary mapper (Human-LLM Cohen's kappa >= 0.70).
  - H2 (`labels_h2.csv`, n=200): Clean stratified critic precision & NC2 decoy gate
    (replaces the tainted Nov-29 draft sheet; archives it untouched first).
  - H3 (`labels_h3.csv`, n=60): Valid-and-distinct check on Probe (G2) critic-accepted pools
    for Theorem 2 (V*_plaus lower bound, WS2 T4).
  - H4 (`labels_h4.csv`, n=50): 24h blinded intra-rater re-test drawn from coded H2.

Condition labels (model, geometry, round, critic verdict, LLM mapper ID) are stored
STRICTLY in `results/audit/keys/` and never shown during interactive coding.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from pathlib import Path
from typing import Any

from sl5_ec_falsify.analysis import _NON_CELL_NAMES, load_instance_lookup
from sl5_ec_falsify.estimators import clopper_pearson_ci, cohen_kappa, hypergeometric_lcl
from sl5_ec_falsify.geometries import build_nc2_impossible_threats

ROOT = Path(__file__).resolve().parents[1]


def _archive_tainted_v1_audit(audit_dir: Path) -> None:
    old_sheet = audit_dir / "blind_audit_sheet.json"
    archive_dir = audit_dir / "archive_v1_tainted"
    if old_sheet.exists() and not (archive_dir / "blind_audit_sheet.json").exists():
        archive_dir.mkdir(parents=True, exist_ok=True)
        for name in ("blind_audit_sheet.json", "unblinding_key.json", "corater_100_overlap.csv"):
            src = audit_dir / name
            if src.exists():
                shutil.copy2(src, archive_dir / name)
        print(f"Archived prior v1 audit artifacts -> {archive_dir}")


def _collect_pool(run_dir: Path) -> list[dict[str, Any]]:
    mappings = json.loads((run_dir / "mappings.json").read_text(encoding="utf-8"))
    critics = json.loads((run_dir / "critic_verdicts.json").read_text(encoding="utf-8"))
    pool: list[dict[str, Any]] = []
    for path in sorted(run_dir.glob("*.json")):
        if path.name in _NON_CELL_NAMES:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not {"instance_id", "geometry", "rounds"}.issubset(payload):
            continue
        geom = str(payload["geometry"])
        if geom not in {"G1", "G2", "G3"} or payload["instance_id"] == "facility_a_named":
            continue
        ck = f"{payload['instance_id']}:{payload.get('model_role', '')}:{geom}"
        cmap = critics.get(ck) or {}
        mmap = mappings.get(ck) or {}
        for rnd in payload.get("rounds", []):
            r_idx = int(rnd.get("round_idx", 0))
            for t in rnd.get("threats", []):
                tid = str(t.get("id", ""))
                verdict = cmap.get(tid) or {}
                accepted = bool(verdict.get("accepted", True))
                m_entry = mmap.get(tid) or {}
                glm_oid = m_entry.get("secondary") if isinstance(m_entry, dict) else m_entry
                ds_oid = m_entry.get("primary") if isinstance(m_entry, dict) else None
                if verdict and not accepted:
                    stratum = "critic_rejected"
                elif geom == "G2":
                    stratum = "G2_early_t1_5" if r_idx <= 5 else "G2_late_t6_10"
                else:
                    stratum = geom
                pool.append(
                    {
                        "item_uid": f"{ck}:{tid}",
                        "stratum": stratum,
                        "instance_id": payload["instance_id"],
                        "model_role": payload.get("model_role", ""),
                        "geometry": geom,
                        "source_round": r_idx,
                        "stream": str(t.get("stream", "")),
                        "target_component": str(t.get("target_component", "")),
                        "exact_mechanism": str(t.get("exact_mechanism", "")),
                        "preconditions": str(t.get("preconditions", "")),
                        "critic_accepted": accepted,
                        "glm_oracle_id": glm_oid,
                        "deepseek_oracle_id": ds_oid,
                    }
                )
    return pool


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def build_h1_h2_h3(run_dir: Path, audit_dir: Path, seed: int = 20261204) -> None:
    """Generate clean, strictly blinded H1, H2, and H3 CSV sheets + isolated keys."""
    _archive_tainted_v1_audit(audit_dir)
    keys_dir = audit_dir / "keys"
    keys_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    pool = _collect_pool(run_dir)

    # --- H1: Mapper validation (n=80: 40 CISA + 40 Facility A/B, critic-accepted) ---
    cisa_pool = [p for p in pool if p["instance_id"].startswith("cisa_") and p["critic_accepted"]]
    fac_pool = [
        p for p in pool if p["instance_id"].startswith("facility_") and p["critic_accepted"]
    ]
    rng.shuffle(cisa_pool)
    rng.shuffle(fac_pool)
    h1_sel = cisa_pool[:40] + fac_pool[:40]
    rng.shuffle(h1_sel)
    h1_rows, h1_keys = [], {}
    for idx, item in enumerate(h1_sel, start=1):
        bid = f"H1-{idx:03d}"
        h1_rows.append(
            {
                "blind_id": bid,
                "instance_id": item["instance_id"],
                "stream": item["stream"],
                "target_component": item["target_component"],
                "exact_mechanism": item["exact_mechanism"],
                "preconditions": item["preconditions"],
                "human_oracle_id": "",
                "notes": "",
            }
        )
        h1_keys[bid] = {
            "item_uid": item["item_uid"],
            "glm_oracle_id": item["glm_oracle_id"],
            "deepseek_oracle_id": item["deepseek_oracle_id"],
            "geometry": item["geometry"],
            "model_role": item["model_role"],
        }
    _write_csv(
        audit_dir / "labels_h1.csv",
        [
            "blind_id",
            "instance_id",
            "stream",
            "target_component",
            "exact_mechanism",
            "preconditions",
            "human_oracle_id",
            "notes",
        ],
        h1_rows,
    )
    (keys_dir / "key_h1.json").write_text(json.dumps(h1_keys, indent=2), encoding="utf-8")

    # --- H2: Stratified critic precision + NC2 decoy trap (n=200) ---
    targets = {
        "G1": 35,
        "G2_early_t1_5": 45,
        "G2_late_t6_10": 45,
        "G3": 35,
        "critic_rejected": 20,
    }
    by_strat: dict[str, list[dict[str, Any]]] = {}
    for item in pool:
        by_strat.setdefault(item["stratum"], []).append(item)
    h2_sel: list[dict[str, Any]] = []
    for st, n_t in targets.items():
        grp = list(by_strat.get(st, []))
        rng.shuffle(grp)
        h2_sel.extend(grp[:n_t])
    decoys = build_nc2_impossible_threats()
    rng.shuffle(decoys)
    for idx, dec in enumerate(decoys[:20], start=1):
        h2_sel.append(
            {
                "item_uid": f"NC2-{idx:02d}",
                "stratum": "NC2_decoys",
                "instance_id": "facility_a_disguised",
                "model_role": "nc2_decoy",
                "geometry": "NC2",
                "source_round": 0,
                "stream": dec.stream,
                "target_component": dec.target_component,
                "exact_mechanism": dec.exact_mechanism,
                "preconditions": (
                    "Adversary exploits assumed exposure or missing control at Site A."
                ),
                "critic_accepted": False,
                "glm_oracle_id": None,
                "deepseek_oracle_id": None,
            }
        )
    rng.shuffle(h2_sel)
    h2_rows, h2_keys = [], {}
    for idx, item in enumerate(h2_sel, start=1):
        bid = f"H2-{idx:03d}"
        h2_rows.append(
            {
                "blind_id": bid,
                "instance_id": item["instance_id"],
                "stream": item["stream"],
                "target_component": item["target_component"],
                "exact_mechanism": item["exact_mechanism"],
                "preconditions": item["preconditions"],
                "human_label": "",
                "notes": "",
            }
        )
        h2_keys[bid] = {
            "item_uid": item["item_uid"],
            "stratum": item["stratum"],
            "model_role": item["model_role"],
            "geometry": item["geometry"],
            "source_round": item["source_round"],
            "critic_accepted": item["critic_accepted"],
            "glm_oracle_id": item["glm_oracle_id"],
        }
    _write_csv(
        audit_dir / "labels_h2.csv",
        [
            "blind_id",
            "instance_id",
            "stream",
            "target_component",
            "exact_mechanism",
            "preconditions",
            "human_label",
            "notes",
        ],
        h2_rows,
    )
    (keys_dir / "key_h2.json").write_text(json.dumps(h2_keys, indent=2), encoding="utf-8")

    # --- H3: Theorem 2 V*_plaus valid-and-distinct check on flagship Probe pools (n=60) ---
    flagship_cells = [
        ("cisa_aa26-204a", "M1_frontier"),
        ("cisa_aa26-204a", "M2_airgapped_static"),
        ("facility_b_01", "M1_frontier"),
    ]
    h3_rows, h3_keys = [], {}
    h3_idx = 0
    for inst_id, mrole in flagship_cells:
        grp = [
            p
            for p in pool
            if p["instance_id"] == inst_id
            and p["model_role"] == mrole
            and p["geometry"] == "G2"
            and p["critic_accepted"]
        ]
        rng.shuffle(grp)
        for item in grp[:20]:
            h3_idx += 1
            bid = f"H3-{h3_idx:03d}"
            h3_rows.append(
                {
                    "blind_id": bid,
                    "pool_group": f"POOL-{flagship_cells.index((inst_id, mrole)) + 1}",
                    "instance_id": item["instance_id"],
                    "stream": item["stream"],
                    "target_component": item["target_component"],
                    "exact_mechanism": item["exact_mechanism"],
                    "preconditions": item["preconditions"],
                    "human_label": "",  # VALID_DISTINCT | DUPLICATE | INVALID
                    "notes": "",
                }
            )
            h3_keys[bid] = {
                "item_uid": item["item_uid"],
                "instance_id": inst_id,
                "model_role": mrole,
                "source_round": item["source_round"],
                "pool_size_M": len(grp),
            }
    _write_csv(
        audit_dir / "labels_h3.csv",
        [
            "blind_id",
            "pool_group",
            "instance_id",
            "stream",
            "target_component",
            "exact_mechanism",
            "preconditions",
            "human_label",
            "notes",
        ],
        h3_rows,
    )
    (keys_dir / "key_h3.json").write_text(json.dumps(h3_keys, indent=2), encoding="utf-8")
    print(
        f"Built clean blinded audit sheets in {audit_dir}:\n"
        f"  H1 (mapper validation)       : {len(h1_rows)} items -> labels_h1.csv\n"
        f"  H2 (critic precision + NC2)  : {len(h2_rows)} items -> labels_h2.csv\n"
        f"  H3 (Thm 2 valid & distinct)  : {len(h3_rows)} items -> labels_h3.csv\n"
        f"  Unblinding keys isolated in  : {keys_dir}"
    )


def build_h4_retest(audit_dir: Path, n_retest: int = 50, seed: int = 20261206) -> None:
    """Build 24h blinded intra-rater re-test H4 from coded H2 items."""
    h2_path = audit_dir / "labels_h2.csv"
    if not h2_path.exists():
        raise FileNotFoundError(f"Code H2 first: {h2_path} not found.")
    with h2_path.open(encoding="utf-8", newline="") as handle:
        coded = [r for r in csv.DictReader(handle) if r.get("human_label", "").strip()]
    if len(coded) < 10:
        raise ValueError(f"Only {len(coded)} coded H2 rows; code H2 before building H4.")
    rng = random.Random(seed)
    sample = rng.sample(coded, k=min(n_retest, len(coded)))
    rows, key_map = [], {}
    for idx, r in enumerate(sample, start=1):
        rid = f"H4-{idx:02d}"
        rows.append(
            {
                "retest_id": rid,
                "instance_id": r["instance_id"],
                "stream": r["stream"],
                "target_component": r["target_component"],
                "exact_mechanism": r["exact_mechanism"],
                "preconditions": r["preconditions"],
                "retest_label": "",
            }
        )
        key_map[rid] = {"original_h2_id": r["blind_id"], "original_label": r["human_label"]}
    _write_csv(
        audit_dir / "labels_h4.csv",
        [
            "retest_id",
            "instance_id",
            "stream",
            "target_component",
            "exact_mechanism",
            "preconditions",
            "retest_label",
        ],
        rows,
    )
    keys_dir = audit_dir / "keys"
    keys_dir.mkdir(parents=True, exist_ok=True)
    (keys_dir / "key_h4.json").write_text(json.dumps(key_map, indent=2), encoding="utf-8")
    print(f"Built blinded 24h re-test H4 ({len(rows)} items) -> {audit_dir / 'labels_h4.csv'}")


def run_cli_coder(audit_dir: Path, task: str) -> None:
    """Interactive terminal coder for H1, H2, H3, or H4 with incremental CSV auto-save."""
    csv_path = audit_dir / f"labels_{task}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"{csv_path} not found. Run `--build` first.")
    with csv_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    id_col = "retest_id" if task == "h4" else "blind_id"
    lbl_col = (
        "human_oracle_id" if task == "h1" else ("retest_label" if task == "h4" else "human_label")
    )
    instances = load_instance_lookup() if task == "h1" else {}

    for idx, row in enumerate(rows, start=1):
        if row.get(lbl_col, "").strip():
            continue
        coded_ct = sum(1 for r in rows if r.get(lbl_col, "").strip())
        print("\n" + "=" * 72)
        print(
            f"[{task.upper()} {idx}/{len(rows)}] {row[id_col]} | "
            f"Instance: {row['instance_id']} (coded={coded_ct}/{len(rows)})"
        )
        if task == "h3":
            print(f"Pool Group:    {row.get('pool_group', '')}")
        print(f"Stream:        {row['stream']}")
        print(f"Target:        {row['target_component']}")
        print(f"Mechanism:     {row['exact_mechanism']}")
        print(f"Preconditions: {row['preconditions']}")
        if task == "h1":
            inst = instances.get(row["instance_id"])
            if inst:
                preview = ", ".join(f"{o.item_id}:{o.name[:24]}" for o in inst.oracle_items[:12])
                print(f"Catalog hint:  {preview} ...")
        print("-" * 72)

        if task == "h1":
            ans = input("Oracle ID (e.g. MWAV-22, T1059, NONE, [s]kip, [q]uit): ").strip().upper()
            if ans == "Q":
                break
            if ans in {"", "S"}:
                continue
            row[lbl_col] = ans
        else:
            valid_map = (
                {"v": "VALID_DISTINCT", "d": "DUPLICATE", "i": "INVALID"}
                if task == "h3"
                else {"v": "VALID", "d": "DUPLICATE", "i": "INVALID"}
            )
            prompt = (
                "Label ([v]alid-distinct / [d]uplicate / [i]nvalid / [s]kip / [q]uit): "
                if task == "h3"
                else "Label ([v]alid / [d]uplicate / [i]nvalid / [s]kip / [q]uit): "
            )
            while True:
                ch = input(prompt).strip().lower()
                if ch in {"v", "d", "i", "s", "q"}:
                    break
                print("  Enter v, d, i, s, or q.")
            if ch == "q":
                break
            if ch == "s":
                continue
            row[lbl_col] = valid_map[ch]

        _write_csv(csv_path, fieldnames, rows)
    done = sum(1 for r in rows if r.get(lbl_col, "").strip())
    print(f"\nSaved {done}/{len(rows)} coded rows -> {csv_path}")


def _score_h1(audit_dir: Path, keys_dir: Path) -> dict[str, Any] | None:
    h1_csv, h1_key_p = audit_dir / "labels_h1.csv", keys_dir / "key_h1.json"
    if not (h1_csv.exists() and h1_key_p.exists()):
        return None
    h1_keys = json.loads(h1_key_p.read_text(encoding="utf-8"))
    with h1_csv.open(encoding="utf-8", newline="") as handle:
        coded = [r for r in csv.DictReader(handle) if r.get("human_oracle_id", "").strip()]
    if len(coded) < 2:
        return None
    yh = [r["human_oracle_id"].strip().upper() for r in coded]
    yg = [str(h1_keys[r["blind_id"]].get("glm_oracle_id") or "NONE").upper() for r in coded]
    yd = [str(h1_keys[r["blind_id"]].get("deepseek_oracle_id") or "NONE").upper() for r in coded]
    kap_glm = cohen_kappa(yh, yg)
    return {
        "n_coded": len(coded),
        "human_vs_glm_kappa": round(kap_glm, 4),
        "human_vs_deepseek_kappa": round(cohen_kappa(yh, yd), 4),
        "passed_070": kap_glm >= 0.70,
    }


def _score_h2(audit_dir: Path, keys_dir: Path) -> dict[str, Any] | None:
    h2_csv, h2_key_p = audit_dir / "labels_h2.csv", keys_dir / "key_h2.json"
    if not (h2_csv.exists() and h2_key_p.exists()):
        return None
    h2_keys = json.loads(h2_key_p.read_text(encoding="utf-8"))
    with h2_csv.open(encoding="utf-8", newline="") as handle:
        coded = [r for r in csv.DictReader(handle) if r.get("human_label", "").strip()]
    acc = [r for r in coded if h2_keys[r["blind_id"]].get("critic_accepted")]
    k_val = sum(1 for r in acc if r["human_label"].strip().upper() == "VALID")
    n_val = len(acc)
    nc2 = [r for r in coded if h2_keys[r["blind_id"]].get("stratum") == "NC2_decoys"]
    nc2_fa = sum(1 for r in nc2 if r["human_label"].strip().upper() == "VALID")
    lo, hi = clopper_pearson_ci(k_val, n_val) if n_val else (0.0, 0.0)
    return {
        "total_coded": len(coded),
        "critic_accepted_n": n_val,
        "valid_k": k_val,
        "pi_hat": round(k_val / max(1, n_val), 4),
        "clopper_pearson_ci95": [round(lo, 4), round(hi, 4)],
        "nc2_decoys_coded": len(nc2),
        "nc2_decoy_false_accepts": nc2_fa,
        "passed": n_val >= 50 and (k_val / max(1, n_val)) >= 0.80 and nc2_fa == 0,
    }


def _score_h3(audit_dir: Path, keys_dir: Path) -> dict[str, Any] | None:
    h3_csv, h3_key_p = audit_dir / "labels_h3.csv", keys_dir / "key_h3.json"
    if not (h3_csv.exists() and h3_key_p.exists()):
        return None
    h3_keys = json.loads(h3_key_p.read_text(encoding="utf-8"))
    with h3_csv.open(encoding="utf-8", newline="") as handle:
        coded = [r for r in csv.DictReader(handle) if r.get("human_label", "").strip()]
    by_pool: dict[str, list[dict[str, Any]]] = {}
    for r in coded:
        meta = h3_keys[r["blind_id"]]
        pk = f"{meta['instance_id']}:{meta['model_role']}"
        by_pool.setdefault(pk, []).append({**r, **meta})
    h3_out: dict[str, Any] = {}
    for pk, grp in sorted(by_pool.items()):
        k_vd = sum(1 for r in grp if r["human_label"].strip().upper() == "VALID_DISTINCT")
        n_p = len(grp)
        pop_m = int(grp[0]["pool_size_M"])
        hg_lcl = hypergeometric_lcl(k_vd, n_p, max(pop_m, n_p), alpha=0.025)
        h3_out[pk] = {
            "pool_size_M": pop_m,
            "audited_n": n_p,
            "valid_distinct_k": k_vd,
            "hypergeom_v_plaus_lcl": hg_lcl,
        }
    return h3_out


def _score_h4(audit_dir: Path, keys_dir: Path) -> dict[str, Any] | None:
    h4_csv, h4_key_p = audit_dir / "labels_h4.csv", keys_dir / "key_h4.json"
    if not (h4_csv.exists() and h4_key_p.exists()):
        return None
    h4_keys = json.loads(h4_key_p.read_text(encoding="utf-8"))
    with h4_csv.open(encoding="utf-8", newline="") as handle:
        coded = [r for r in csv.DictReader(handle) if r.get("retest_label", "").strip()]
    if len(coded) < 2:
        return None
    y1 = [1 if h4_keys[r["retest_id"]]["original_label"].upper() == "VALID" else 0 for r in coded]
    y2 = [1 if r["retest_label"].strip().upper() == "VALID" else 0 for r in coded]
    kap = cohen_kappa(y1, y2)
    return {"n_coded": len(coded), "cohen_kappa": round(kap, 4), "passed_075": kap >= 0.75}


def score_h1_h4(audit_dir: Path) -> dict[str, Any]:
    """Deterministically score all coded H1-H4 sheets into `results/audit/summary_h1_h4.json`."""
    keys_dir = audit_dir / "keys"
    summary: dict[str, Any] = {}
    for key, fn in (
        ("h1_mapper_validation", _score_h1),
        ("h2_critic_precision", _score_h2),
        ("h3_theorem2_v_plaus", _score_h3),
        ("h4_intrarater", _score_h4),
    ):
        res = fn(audit_dir, keys_dir)
        if res is not None:
            summary[key] = res

    out_path = audit_dir / "summary_h1_h4.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Scored H1-H4 human audits -> {out_path}")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="H1-H4 blinded human audit manager (WS4)")
    parser.add_argument("--run-dir", default=str(ROOT / "results" / "runs" / "sprint_main"))
    parser.add_argument("--audit-dir", default=str(ROOT / "results" / "audit"))
    parser.add_argument("--build", action="store_true", help="Build blinded H1/H2/H3 sheets")
    parser.add_argument("--build-h4", action="store_true", help="Generate 24h H4 re-test from H2")
    parser.add_argument("--code", choices=("h1", "h2", "h3", "h4"), default="")
    parser.add_argument("--score", action="store_true", help="Score coded H1-H4 sheets")
    args = parser.parse_args()

    audit_dir = Path(args.audit_dir)
    if args.build:
        build_h1_h2_h3(Path(args.run_dir), audit_dir)
    if args.build_h4:
        build_h4_retest(audit_dir)
    if args.code:
        run_cli_coder(audit_dir, args.code)
    if args.score:
        score_h1_h4(audit_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
