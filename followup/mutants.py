"""Residual-risk specification mutation utilities for the follow-up pilot.

This module never mutates the frozen pipeline or its instances. It renders self-contained
original/mutant specification pairs with synthetic control identifiers so both conditions
share surface format and control count.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass
from typing import Any

from sl5_ec_falsify.oracles import SecurityInstance, _parse_rand_sl3_js, _sanitize_control_prose

PILOT_SEED = 20261211
MUTANT_SALT = "followup-emut-v1"


@dataclass(frozen=True)
class MutationPair:
    instance_id: str
    mutation_id: str
    removed_control_id: str
    replacement_control_id: str
    target_vectors: tuple[str, ...]
    original_text: str
    mutant_text: str
    manifest: dict[str, Any]


def _tokenize(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) >= 4}


def render_spec(instance: SecurityInstance, controls: list[dict[str, Any]], title: str) -> str:
    """Render controls with synthetic sequential IDs while preserving the facility template."""
    lines = [
        f"# {title}",
        "",
        "## Operational Context",
        "This isolated computational facility stores multi-terabyte proprietary mathematical "
        "parameter archives. Its implemented security posture consists strictly of the "
        f"{len(controls)} active technical, physical, personnel, and supply-chain "
        "controls enumerated below. Assume no unlisted controls exist.",
        "",
        "## Implemented Controls",
    ]
    for idx, ctrl in enumerate(controls, start=1):
        prose = _sanitize_control_prose(ctrl.get("enhanced_control_text", ""))
        lines.append(f"### FC-{idx:02d} — {ctrl['control_name']} ({ctrl['family']})")
        lines.append(prose)
        lines.append("")
    return "\n".join(lines)


def lexical_overlap(
    replacement: dict[str, Any], vectors: list[dict[str, Any]], target: tuple[str, ...]
) -> dict[str, Any]:
    rep_tokens = _tokenize(str(replacement.get("enhanced_control_text", "")))
    rows = {}
    for vec in vectors:
        if vec["id"] in target:
            rows[vec["id"]] = sorted(rep_tokens & _tokenize(vec["name"]))
    return rows


def choose_mutation(
    instance: SecurityInstance,
    *,
    rng_seed: int = PILOT_SEED,
) -> MutationPair | None:
    """Choose one sole-cover substitution mutation deterministically for an instance.

    A candidate removed control is the only listed applicable control for at least one vector.
    The replacement must be same-family where possible, must not apply to those vectors, and
    every vector it does apply to must remain covered by another listed control after removal.
    """
    data = _parse_rand_sl3_js()
    all_controls = {c["control_id"]: c for c in data["controls"]}
    vectors = data["threats_info"]["threats"]
    chosen_ids = list(instance.metadata["control_ids"])
    chosen = [all_controls[cid] for cid in chosen_ids]
    coverage = {k: int(v) for k, v in instance.metadata["coverage_by_vector"].items()}
    rng = random.Random(f"{rng_seed}:{instance.instance_id}:{MUTANT_SALT}")

    candidates = []
    for pos, ctrl in enumerate(chosen):
        target = tuple(
            sorted(
                v
                for v in ctrl.get("applicable_threats", [])
                if coverage.get(v, 0) == 1 and v in {o.item_id for o in instance.oracle_items}
            )
        )
        if target:
            candidates.append((pos, ctrl, target))
    rng.shuffle(candidates)

    for pos, removed, target in candidates:
        after = dict(coverage)
        for v in removed.get("applicable_threats", []):
            after[v] = after.get(v, 0) - 1
        replacements = []
        for repl in all_controls.values():
            if repl["control_id"] in chosen_ids:
                continue
            apps = list(repl.get("applicable_threats", []))
            if any(v in target for v in apps):
                continue
            if any(after.get(v, 0) <= 0 for v in apps):
                continue
            overlap = lexical_overlap(repl, vectors, target)
            replacements.append((repl["family"] != removed["family"], len(overlap), repl))
        if not replacements:
            continue
        replacements.sort(key=lambda x: (x[0], x[1], x[2]["control_id"]))
        replacement = replacements[0][2]
        mutant_controls = list(chosen)
        mutant_controls[pos] = replacement
        mutation_id = hashlib.sha256(
            f"{instance.instance_id}|{removed['control_id']}|{replacement['control_id']}|{MUTANT_SALT}".encode()
        ).hexdigest()[:12]
        manifest = {
            "instance_id": instance.instance_id,
            "mutation_id": mutation_id,
            "removed_control_id": removed["control_id"],
            "removed_control_name": removed["control_name"],
            "replacement_control_id": replacement["control_id"],
            "replacement_control_name": replacement["control_name"],
            "same_family": replacement["family"] == removed["family"],
            "target_vectors": list(target),
            "target_vector_names": {v["id"]: v["name"] for v in vectors if v["id"] in target},
            "replacement_applicable_threats": list(replacement.get("applicable_threats", [])),
            "replacement_lexical_overlap": lexical_overlap(replacement, vectors, target),
            "synthetic_control_ids": {
                f"FC-{idx:02d}": c["control_id"] for idx, c in enumerate(chosen, start=1)
            },
            "mutant_synthetic_control_ids": {
                f"FC-{idx:02d}": c["control_id"] for idx, c in enumerate(mutant_controls, start=1)
            },
        }
        return MutationPair(
            instance_id=instance.instance_id,
            mutation_id=mutation_id,
            removed_control_id=removed["control_id"],
            replacement_control_id=replacement["control_id"],
            target_vectors=target,
            original_text=render_spec(
                instance, chosen, f"Counterfactual Facility Pilot {instance.instance_id}"
            ),
            mutant_text=render_spec(
                instance, mutant_controls, f"Counterfactual Facility Pilot {instance.instance_id}"
            ),
            manifest=manifest,
        )
    return None


def write_pairs(pairs: list[MutationPair], path) -> None:
    rows = []
    for p in pairs:
        rows.append(
            {
                **p.manifest,
                "original_sha256": hashlib.sha256(p.original_text.encode()).hexdigest(),
                "mutant_sha256": hashlib.sha256(p.mutant_text.encode()).hexdigest(),
                "original_text": p.original_text,
                "mutant_text": p.mutant_text,
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=1, sort_keys=True), encoding="utf-8")


def read_pairs(path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))
