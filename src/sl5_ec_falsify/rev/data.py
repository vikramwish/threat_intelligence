"""Single scoring path from raw run cells plus judge outputs to per-cell incidence matrices.

The oracle is used here only for scoring: a proposed threat counts as a hit when the critic
accepted it and the mapper assigned it an oracle ID of the instance.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from sl5_ec_falsify.oracles import SecurityInstance

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "results" / "runs"
NON_CELL = {
    "manifest.json",
    "mappings.json",
    "critic_verdicts.json",
    "mappings_seeded.json",
    "critic_verdicts_seeded.json",
    "nc2_report.json",
    "metrics.json",
    "smoke_summary.json",
}
ARM_OF_GEOMETRY = {"G1": "Repeat", "G2": "Probe", "G3": "Lenses"}
SEED_RE = re.compile(r"_seed(\d+)$")
LENS_NAMED_CATEGORIES = frozenset(
    {
        "Human Intelligence",
        "Unauthorized Physical Access to Systems",
        "Supply Chain Attacks",
        "Nontrivial Access to Data or Networks",
    }
)


def family_of(instance_id: str) -> str:
    """Benchmark family: CISA, SL5-Disg or RAND-SL3 (named control kept separate)."""
    if instance_id.startswith("cisa_"):
        return "CISA"
    if instance_id == "facility_a_disguised":
        return "SL5-Disg"
    if instance_id.startswith(("facility_b_", "facility_c_")):
        return "RAND-SL3"
    return "control"


def model_short(model_role: str) -> str:
    if "+" in model_role:
        return "both"
    return "M1" if model_role.startswith("M1") else "M2"


@lru_cache(maxsize=1)
def dev_instances() -> dict[str, SecurityInstance]:
    from sl5_ec_falsify.analysis import load_instance_lookup

    return load_instance_lookup()


def dev_instance_ids() -> list[str]:
    return sorted(i for i in dev_instances() if family_of(i) != "control" and "aa24" not in i)


@dataclass
class CellScore:
    """One (instance, model, arm[, seed]) cell scored against the oracle."""

    instance_id: str
    model: str
    arm: str
    seed: int
    stem: str
    oracle_ids: list[str]
    inc: np.ndarray  # calls x oracle items, 0/1
    mentions: np.ndarray  # calls x oracle items, accepted+mapped threat counts
    n_threats: int
    n_hits: int
    n_rejected: int
    calls: int
    completion_tokens: int
    prompt_tokens: int
    # (normalised mechanism, oracle id[, critic duplicate flag])
    accepted_mechanisms: list[tuple[Any, ...]]
    judged: bool
    stopped_early_round: int | None = None
    tokens_by_model: dict[str, int] | None = None  # only for cells that mix models

    @property
    def s_true(self) -> int:
        return len(self.oracle_ids)

    @property
    def detected(self) -> set[str]:
        return {o for o, f in zip(self.oracle_ids, self.inc.any(axis=0), strict=True) if f}

    @property
    def n_distinct_accepted(self) -> int:
        """Oracle-free count: accepted mechanisms the critic did not flag as duplicates."""
        return len({m[0] for m in self.accepted_mechanisms if not (len(m) > 2 and m[2])})

    @property
    def recall(self) -> float:
        return len(self.detected) / self.s_true

    @property
    def off_oracle_or_rejected_rate(self) -> float:
        return 1.0 - self.n_hits / self.n_threats if self.n_threats else float("nan")

    @property
    def critic_rejection_rate(self) -> float:
        return self.n_rejected / self.n_threats if self.n_threats else float("nan")


class Judgments:
    """Critic verdicts and mapper labels for the cells of one run directory."""

    def __init__(self, judge_dir: Path, slot: str) -> None:
        self.slot = slot

        def _load(name: str) -> dict[str, Any]:
            seeded = judge_dir / name.replace(".json", "_seeded.json")
            path = seeded if seeded.exists() else judge_dir / name
            return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

        self.mappings = _load("mappings.json")
        self.critics = _load("critic_verdicts.json")

    def _keys(self, stem: str, cell: dict[str, Any]) -> list[str]:
        geom = SEED_RE.sub("", str(cell["geometry"]))
        base = f"{cell['instance_id']}:{cell.get('model_role', '')}"
        seed = SEED_RE.search(stem)
        keys = [stem]
        if seed:
            keys.append(f"{base}:{geom}_seed{seed.group(1)}")
        keys.append(f"{base}:{cell['geometry']}")
        return keys

    def get(
        self, stem: str, cell: dict[str, Any]
    ) -> tuple[dict[str, str | None], dict[str, dict[str, Any]] | None]:
        raw: dict[str, Any] = {}
        crit: dict[str, dict[str, Any]] | None = None
        for k in self._keys(stem, cell):
            if not raw and self.mappings.get(k):
                raw = self.mappings[k]
            if crit is None and self.critics.get(k):
                crit = self.critics[k]
        other = "primary" if self.slot == "secondary" else "secondary"
        tmap: dict[str, str | None] = {}
        for tid, v in raw.items():
            if isinstance(v, dict):
                tmap[str(tid)] = v.get(self.slot) if self.slot in v else v.get(other)
            else:
                tmap[str(tid)] = v
        return tmap, crit


def norm_mechanism(text: object) -> str:
    return " ".join(str(text or "").lower().split())[:200]


def score_cell(
    stem: str,
    cell: dict[str, Any],
    instance: SecurityInstance,
    tmap: dict[str, str | None],
    critics: dict[str, dict[str, Any]] | None,
) -> CellScore:
    oracle_ids = [o.item_id for o in instance.oracle_items]
    col = {o: i for i, o in enumerate(oracle_ids)}
    rounds = cell.get("rounds", [])
    inc = np.zeros((len(rounds), len(oracle_ids)), dtype=int)
    mentions = np.zeros_like(inc)
    n = hits = rej = 0
    accepted: list[tuple[str, str | None]] = []
    for r_i, rnd in enumerate(rounds):
        for threat in rnd.get("threats", []):
            n += 1
            tid = str(threat.get("id", ""))
            ok = True if critics is None else bool((critics.get(tid) or {}).get("accepted"))
            oid = tmap.get(tid)
            if not ok:
                rej += 1
                continue
            dup = bool((critics or {}).get(tid, {}).get("duplicate", False))
            accepted.append((norm_mechanism(threat.get("exact_mechanism")), oid, dup))
            if oid in col:
                inc[r_i, col[oid]] = 1
                mentions[r_i, col[oid]] += 1
                hits += 1
    geom = SEED_RE.sub("", str(cell["geometry"]))
    seed = SEED_RE.search(stem)
    return CellScore(
        instance_id=instance.instance_id,
        model=model_short(str(cell.get("model_role", ""))),
        arm=ARM_OF_GEOMETRY.get(geom, geom),
        seed=int(seed.group(1)) if seed else 1,
        stem=stem,
        oracle_ids=oracle_ids,
        inc=inc,
        mentions=mentions,
        n_threats=n,
        n_hits=hits,
        n_rejected=rej,
        calls=len(rounds),
        completion_tokens=sum(int(r.get("completion_tokens", 0) or 0) for r in rounds),
        prompt_tokens=sum(int(r.get("prompt_tokens", 0) or 0) for r in rounds),
        accepted_mechanisms=accepted,
        judged=bool(tmap),
        stopped_early_round=cell.get("stopped_early_round"),
        tokens_by_model={
            m: sum(int(r.get("completion_tokens", 0) or 0) for r in rounds if r.get("model") == m)
            for m in ("M1", "M2")
        }
        if any("model" in r for r in rounds)
        else None,
    )


def iter_cell_files(run_dir: Path) -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    for path in sorted(run_dir.glob("*.json")):
        if path.name in NON_CELL:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and {"instance_id", "geometry", "rounds"} <= set(payload):
            out.append((path.stem, payload))
    return out


def score_run(
    run_dir: Path,
    judge_dir: Path | None = None,
    *,
    slot: str,
    instances: dict[str, SecurityInstance] | None = None,
    require_judged: bool = True,
) -> list[CellScore]:
    """Score every primary cell (no NC1 controls) of `run_dir` with judge outputs in `judge_dir`."""
    insts = instances if instances is not None else dev_instances()
    judg = Judgments(judge_dir or run_dir, slot)
    out: list[CellScore] = []
    for stem, cell in iter_cell_files(run_dir):
        inst = insts.get(str(cell["instance_id"]))
        if inst is None or "NC1" in stem:
            continue
        tmap, crit = judg.get(stem, cell)
        if require_judged and not tmap:
            continue
        out.append(score_cell(stem, cell, inst, tmap, crit))
    return out
