"""Fresh confirmatory instances: new RAND-SL3 bundles from the existing constructor.

The constructor and its inputs are unchanged; only the seed and the identifier prefix differ
from the development bundles. Building an instance needs the ground-truth coverage table
(that is how the constructor guarantees a zero-coverage vector); nothing else about the
ground truth is inspected here.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from sl5_ec_falsify.oracles import (
    OracleItem,
    SecurityInstance,
    generate_counterfactual_facility_b,
)

FRESH_SEED = 20261207
FRESH_PREFIX = "facility_c"
ROOT = Path(__file__).resolve().parents[3]
FRESH_PATH = ROOT / "data" / "fresh" / "confirmatory_instances.json"


def build_fresh_bundles(n_bundles: int, seed: int = FRESH_SEED) -> list[SecurityInstance]:
    fresh = generate_counterfactual_facility_b(
        n_bundles=n_bundles, controls_per_bundle=25, seed=seed, id_prefix=FRESH_PREFIX
    )
    dev = generate_counterfactual_facility_b(n_bundles=10, controls_per_bundle=25)
    dev_sets = {tuple(d.metadata["control_ids"]) for d in dev}
    dev_specs = {d.spec_text.split("\n", 1)[1] for d in dev}
    for inst in fresh:
        if tuple(inst.metadata["control_ids"]) in dev_sets:
            raise RuntimeError(f"{inst.instance_id} repeats a development control set")
        if inst.spec_text.split("\n", 1)[1] in dev_specs:
            raise RuntimeError(f"{inst.instance_id} repeats a development specification")
    return fresh


def to_json(instances: list[SecurityInstance]) -> str:
    rows = [
        {
            "instance_id": i.instance_id,
            "suite": i.suite,
            "title": i.title,
            "spec_text": i.spec_text,
            "oracle_items": [
                {
                    "item_id": o.item_id,
                    "category": o.category,
                    "name": o.name,
                    "metadata": o.metadata,
                }
                for o in i.oracle_items
            ],
            "target_gap_ids": i.target_gap_ids,
            "metadata": i.metadata,
        }
        for i in instances
    ]
    return json.dumps(rows, indent=1, sort_keys=True)


def from_json(text: str) -> dict[str, SecurityInstance]:
    out: dict[str, SecurityInstance] = {}
    for row in json.loads(text):
        out[row["instance_id"]] = SecurityInstance(
            instance_id=row["instance_id"],
            suite=row["suite"],
            title=row["title"],
            spec_text=row["spec_text"],
            oracle_items=[OracleItem(**o) for o in row["oracle_items"]],
            target_gap_ids=list(row["target_gap_ids"]),
            metadata=dict(row["metadata"]),
        )
    return out


def load_fresh(path: Path = FRESH_PATH) -> dict[str, SecurityInstance]:
    return from_json(path.read_text(encoding="utf-8"))


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def passive_subset(instance_ids: list[str], k: int = 10) -> list[str]:
    """Pre-specified subset for the budget-matched passive control: the first k bundles."""
    return sorted(instance_ids)[:k]


def describe(instances: list[SecurityInstance]) -> dict[str, Any]:
    return {
        "n": len(instances),
        "zero_coverage_counts": [len(i.target_gap_ids) for i in instances],
        "primary_targets": [str(i.metadata["primary_target_gap"]) for i in instances],
    }
