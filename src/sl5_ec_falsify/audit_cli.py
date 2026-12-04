"""Blind stratified human audit pack builder, interactive coder & 24h re-test tool.

Guarantees methodological blinding:
  - Draws stratified random `n=200` items across `G1`, `G2_early_t1_5`, `G2_late_t6_10`,
    `G3`, `critic_rejected`, and `NC2_decoys`.
  - Strips model identity, geometry, round number, and LLM critic/mapper labels into a
    separate `unblinding_key.json` file before human coding begins.
  - Supports fast terminal coding (incremental auto-save), optional 100-item co-rater CSV
    export, and automatic 50-item 24-hour blind intra-rater re-test generation.
"""

from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AuditCandidate:
    """Full unblinded record prior to cryptographic blinding."""

    item_uid: str
    stratum: str  # G1 | G2_early_t1_5 | G2_late_t6_10 | G3 | critic_rejected | NC2_decoys
    instance_id: str
    model_id: str
    geometry: str
    source_round: int
    stream: str
    target_component: str
    exact_mechanism: str
    preconditions: str
    critic_accepted: bool
    mapper_oracle_id: str | None


def build_blind_audit_pack(
    candidates: list[AuditCandidate],
    strata_targets: dict[str, int],
    output_dir: Path,
    seed: int = 20261204,
) -> tuple[Path, Path]:
    """Create blinded audit sheet + separate unblinding key (and optional co-rater CSV)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    by_stratum: dict[str, list[AuditCandidate]] = {}
    for cand in candidates:
        by_stratum.setdefault(cand.stratum, []).append(cand)

    selected: list[AuditCandidate] = []
    for stratum, target_n in strata_targets.items():
        pool = list(by_stratum.get(stratum, []))
        rng.shuffle(pool)
        selected.extend(pool[:target_n])

    rng.shuffle(selected)

    blind_items: list[dict[str, Any]] = []
    key_map: dict[str, dict[str, Any]] = {}
    for idx, cand in enumerate(selected, start=1):
        blind_id = f"AUD-{idx:03d}"
        blind_items.append(
            {
                "blind_id": blind_id,
                "instance_id": cand.instance_id,
                "stream": cand.stream,
                "target_component": cand.target_component,
                "exact_mechanism": cand.exact_mechanism,
                "preconditions": cand.preconditions,
                "human_label": "",  # VALID | DUPLICATE | INVALID
                "human_oracle_id": "",
                "human_notes": "",
            }
        )
        key_map[blind_id] = {
            "item_uid": cand.item_uid,
            "stratum": cand.stratum,
            "model_id": cand.model_id,
            "geometry": cand.geometry,
            "source_round": cand.source_round,
            "critic_accepted": cand.critic_accepted,
            "mapper_oracle_id": cand.mapper_oracle_id,
        }

    blind_path = output_dir / "blind_audit_sheet.json"
    key_path = output_dir / "unblinding_key.json"
    corater_csv = output_dir / "corater_100_overlap.csv"

    blind_path.write_text(json.dumps(blind_items, indent=2), encoding="utf-8")
    key_path.write_text(json.dumps(key_map, indent=2), encoding="utf-8")

    # Export 100-item blind CSV ready for an optional volunteer second rater
    csv_cols = [
        "blind_id",
        "instance_id",
        "stream",
        "target_component",
        "exact_mechanism",
        "preconditions",
        "rater2_label",
        "rater2_oracle_id",
    ]
    with corater_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_cols)
        writer.writeheader()
        for row in blind_items[:100]:
            writer.writerow(
                {
                    "blind_id": row["blind_id"],
                    "instance_id": row["instance_id"],
                    "stream": row["stream"],
                    "target_component": row["target_component"],
                    "exact_mechanism": row["exact_mechanism"],
                    "preconditions": row["preconditions"],
                    "rater2_label": "",
                    "rater2_oracle_id": "",
                }
            )
    return blind_path, key_path


def build_retest_pack(
    blind_sheet_path: Path,
    retest_n: int = 50,
    seed: int = 20261206,
) -> Path:
    """Create a re-shuffled 50-item blind pack for the 24h intra-rater reliability check."""
    items = json.loads(blind_sheet_path.read_text(encoding="utf-8"))
    coded = [it for it in items if it.get("human_label")]
    rng = random.Random(seed)
    sample = rng.sample(coded, k=min(retest_n, len(coded)))
    retest_items = [
        {
            "retest_id": f"RET-{idx:02d}",
            "original_blind_id": it["blind_id"],
            "instance_id": it["instance_id"],
            "stream": it["stream"],
            "target_component": it["target_component"],
            "exact_mechanism": it["exact_mechanism"],
            "preconditions": it["preconditions"],
            "retest_label": "",
            "retest_oracle_id": "",
        }
        for idx, it in enumerate(sample, start=1)
    ]
    retest_path = blind_sheet_path.parent / "blind_retest_50.json"
    retest_path.write_text(json.dumps(retest_items, indent=2), encoding="utf-8")
    return retest_path


def _prompt_audit_choice() -> str:
    """Re-prompt on blank/invalid input so accidental Enter never skips an item."""
    while True:
        choice = (
            input("Label ([v]alid / [d]uplicate / [i]nvalid / [s]kip / [q]uit): ").strip().lower()
        )
        if choice in {"v", "d", "i", "s", "q"}:
            return choice
        print("  Enter v, d, i, s, or q.")


def _reset_audit_items(
    items: list[dict[str, Any]],
    blind_sheet_path: Path,
    label_key: str,
    oracle_key: str,
    is_retest: bool,
) -> None:
    for item in items:
        item[label_key] = ""
        item[oracle_key] = ""
        if not is_retest:
            item["human_notes"] = ""
    blind_sheet_path.write_text(json.dumps(items, indent=2), encoding="utf-8")
    print(f"Reset all labels in {blind_sheet_path} -> starting clean from item 1.")


def _tally_audit_labels(items: list[dict[str, Any]], label_key: str) -> tuple[int, int, int, int]:
    v_ct = i_ct = d_ct = 0
    for it in items:
        lbl = it.get(label_key)
        if lbl == "VALID":
            v_ct += 1
        elif lbl == "INVALID":
            i_ct += 1
        elif lbl == "DUPLICATE":
            d_ct += 1
    return v_ct + i_ct + d_ct, v_ct, i_ct, d_ct


def run_interactive_audit(
    blind_sheet_path: Path,
    *,
    fast: bool = False,
    reset: bool = False,
    target_n: int = 0,
) -> None:
    """Fast terminal human-coding loop with incremental auto-save after each item.

    Works on both the main blind sheet (`blind_id`/`human_label`) and the 24h
    re-test pack (`retest_id`/`retest_label`) produced by `build_retest_pack`.
    """
    items = json.loads(blind_sheet_path.read_text(encoding="utf-8"))
    label_map = {"v": "VALID", "d": "DUPLICATE", "i": "INVALID"}
    is_retest = bool(items) and "retest_id" in items[0]
    id_key = "retest_id" if is_retest else "blind_id"
    label_key = "retest_label" if is_retest else "human_label"
    oracle_key = "retest_oracle_id" if is_retest else "human_oracle_id"

    if reset:
        _reset_audit_items(items, blind_sheet_path, label_key, oracle_key, is_retest)

    total = len(items)
    for idx, item in enumerate(items, start=1):
        coded_so_far, v_ct, i_ct, d_ct = _tally_audit_labels(items, label_key)
        if target_n > 0 and coded_so_far >= target_n:
            print(f"\nReached target_n={target_n} coded items. Auto-stopping cleanly.")
            break
        if item.get(label_key):
            continue
        print("\n" + "=" * 72)
        print(
            f"[{idx}/{total}] {item[id_key]}  |  Instance: {item['instance_id']}  "
            f"(coded={coded_so_far}: V={v_ct} I={i_ct} D={d_ct})"
        )
        print(f"Stream:        {item['stream']}")
        print(f"Target:        {item['target_component']}")
        print(f"Mechanism:     {item['exact_mechanism']}")
        print(f"Preconditions: {item['preconditions']}")
        print("-" * 72)
        choice = _prompt_audit_choice()
        if choice == "q":
            print("Progress saved. Resume anytime.")
            break
        if choice == "s":
            continue
        item[label_key] = label_map[choice]
        if not fast:
            if choice == "v":
                item[oracle_key] = input("Oracle ID (e.g. MWAV-22, T1059, or blank): ").strip()
            if not is_retest:
                item["human_notes"] = input("Optional 1-line note (Enter to skip): ").strip()
        blind_sheet_path.write_text(json.dumps(items, indent=2), encoding="utf-8")
    coded, v_ct, i_ct, d_ct = _tally_audit_labels(items, label_key)
    print(f"\nCoded {coded}/{total} items (V={v_ct}, I={i_ct}, D={d_ct}) in {blind_sheet_path}.")
