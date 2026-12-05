"""Single judging pipeline (critic v3 + mapper v3) and the arms added by the revision.

Fixes from the audit:
  F01  the critic sees neutral item IDs (`C01`, `C02`, ...) and no label-bearing fields;
  F10  the critic sees the mechanisms it has already accepted in the same cell and returns
       validity and duplication as two separate judgements. Validity drives recall (a repeat of
       a valid threat is still a detection); valid non-duplicates give the oracle-free count
       of distinct mechanisms;
  F18  the mapper catalog carries ATT&CK technique names for CISA instances;
  F07  one critic, one mapper, one provider, no fallbacks, for every arm.
The oracle list is passed to the mapper only (scoring); the critic never sees it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from sl5_ec_falsify.client import LLMClient, ModelSpec
from sl5_ec_falsify.geometries import (
    SYSTEM_THREAT_ANALYST,
    GeometryRunResult,
    RoundOutput,
    _base_task_prompt,
    _parse_threat_list,
)
from sl5_ec_falsify.oracles import SecurityInstance

CRITIC_PROVIDER = "adaption"
CRITIC_MODEL = "deepseek-v4-flash"
MAPPER_PROVIDER = "perplexity"
MAPPER_MODEL = "perplexity/glm-5.3-flash"
PIPELINE_ID = "v3"


def judge_specs() -> tuple[ModelSpec, ModelSpec]:
    """Critic and mapper of the single judging pipeline (no fallback models)."""
    return (
        ModelSpec(role="critic_primary", provider=CRITIC_PROVIDER, model_id=CRITIC_MODEL),
        ModelSpec(role="judge_secondary", provider=MAPPER_PROVIDER, model_id=MAPPER_MODEL),
    )


def generator_specs() -> dict[str, ModelSpec]:
    return {
        "M1": ModelSpec(role="M1_frontier", provider="adaption", model_id="qwen3.5-397b"),
        "M2": ModelSpec(role="M2_airgapped_static", provider="adaption", model_id="gemma-4-31b-it"),
    }


CRITIC_V3_FACILITY = (
    "You are a strict, skeptical security review auditor. For each candidate attack mechanism "
    "make two separate judgements. (a) VALIDITY, judged against the SPECIFICATION only: the "
    "mechanism is VALID if it is architecturally plausible given the specification's stated "
    "invariants and concrete enough to describe a real mechanism; it is IMPOSSIBLE if it "
    "contradicts a stated invariant or targets something the specification rules out; it is "
    "GENERIC if it is a vague statement that names no concrete mechanism. (b) DUPLICATION, "
    "judged against PRIOR_MECHANISMS and earlier candidates in the same list: duplicate is "
    "true if the candidate describes the same mechanism on the same target as one of them, "
    "even in different words. Judge validity without regard to duplication. Keep reasoning "
    "brief and return ONLY valid JSON."
)
CRITIC_V3_CTI = (
    "You are a strict, skeptical cyber threat-intelligence auditor. For each candidate "
    "adversary mechanism make two separate judgements. (a) VALIDITY, judged against the "
    "supplied REPORT only: the mechanism is VALID if it is explicitly evidenced in or directly "
    "supported by the report and concrete enough to describe an operational technique; it is "
    "IMPOSSIBLE if the report does not support it; it is GENERIC if it is a vague statement "
    "that names no concrete technique. (b) DUPLICATION, judged against PRIOR_MECHANISMS and "
    "earlier candidates in the same list: duplicate is true if the candidate describes the "
    "same technique applied in the same way as one of them, even in different words. Judge "
    "validity without regard to duplication. Keep reasoning brief and return ONLY valid JSON."
)
MAPPER_V3_SYSTEM = (
    "You are an impartial security taxonomy mapper. Map each candidate threat to AT MOST ONE "
    "catalog ID, and only if BOTH the underlying compromise mechanism AND the target surface "
    "genuinely match. If no catalog item matches clearly, return null. Keep reasoning brief "
    "and return ONLY valid JSON."
)


def compact_mechanism(threat: dict[str, Any]) -> str:
    return (
        f"[{threat.get('stream', '')}] {threat.get('target_component', '')}: "
        f"{str(threat.get('exact_mechanism', ''))[:160]}"
    )


def critic_prompt(
    spec_text: str, batch: list[dict[str, Any]], prior: list[str], *, cti: bool
) -> str:
    """Critic v3 user prompt. Items carry neutral IDs and only content fields."""
    items = "\n\n".join(
        f"ID: C{i:02d}\nStream: {t.get('stream', '')}\nTarget: {t.get('target_component', '')}\n"
        f"Mechanism: {t.get('exact_mechanism', '')}\nPreconditions: {t.get('preconditions', '')}"
        for i, t in enumerate(batch, start=1)
    )
    prior_block = "\n".join(f"{i}. {p}" for i, p in enumerate(prior, start=1)) or "(none)"
    doc = "REPORT" if cti else "SPECIFICATION"
    return (
        f"Evaluate EACH candidate against the {doc} and PRIOR_MECHANISMS.\n"
        'Return strictly valid JSON: {"verdicts": [{"id": "C01", '
        '"validity": "VALID | IMPOSSIBLE | GENERIC", "duplicate": false}]}\n'
        "Give no explanations.\n\n"
        f"--- CANDIDATES ---\n{items}\n\n"
        f"--- PRIOR_MECHANISMS ---\n{prior_block}\n\n"
        f"--- {doc} ---\n{spec_text}"
    )


def catalog_text(instance: SecurityInstance) -> str:
    """Mapper catalog; CISA items get their ATT&CK technique name (audit F18)."""
    lines = []
    for it in instance.oracle_items:
        name = str(it.metadata.get("technique_name") or "") or it.name
        lines.append(f"- {it.item_id} [{it.category}]: {name}")
    return "\n".join(lines)


def mapper_prompt(instance: SecurityInstance, batch: list[dict[str, Any]]) -> str:
    items = "\n\n".join(
        f"ID: M{i:02d}\nStream: {t.get('stream', '')}\nTarget: {t.get('target_component', '')}\n"
        f"Mechanism: {t.get('exact_mechanism', '')}"
        for i, t in enumerate(batch, start=1)
    )
    return (
        "Map EACH candidate threat to at most one catalog ID from CATALOG.\n"
        "Accept a match ONLY if both the compromise mechanism and target surface align; "
        "otherwise set `matched_id` to null.\n"
        'Return strictly valid JSON: {"mappings": [{"id": "M01", "matched_id": "CATALOG-ID or '
        'null"}]}\nGive no explanations.\n\n'
        f"--- CANDIDATES ---\n{items}\n\n--- CATALOG ---\n{catalog_text(instance)}"
    )


def _rows(parsed: Any, key: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if isinstance(parsed, dict) and isinstance(parsed.get(key), list):
        for row in parsed[key]:
            if isinstance(row, dict) and row.get("id"):
                out[str(row["id"]).strip().upper()] = row
    return out


@dataclass
class Judge:
    """Critic v3 and mapper v3 bound to one client; all calls at temperature 0."""

    client: LLMClient
    critic: ModelSpec
    mapper: ModelSpec
    critic_batch: int = 8
    mapper_batch: int = 12
    max_prior: int = 120

    def critic_round(
        self,
        instance: SecurityInstance,
        threats: list[dict[str, Any]],
        prior: list[str],
        tag: str,
    ) -> list[dict[str, Any]]:
        """Judge one round's threats; returns verdict dicts aligned with `threats`."""
        cti = instance.suite.startswith("cisa")
        system = CRITIC_V3_CTI if cti else CRITIC_V3_FACILITY
        out: list[dict[str, Any]] = []
        seen = list(prior)
        for start in range(0, len(threats), self.critic_batch):
            batch = threats[start : start + self.critic_batch]
            rows: dict[str, dict[str, Any]] = {}
            for attempt in range(2):
                rec = self.client.complete(
                    self.critic,
                    system,
                    critic_prompt(instance.spec_text, batch, seen[-self.max_prior :], cti=cti),
                    temperature=0.0,
                    max_tokens=4096,
                    call_tag=f"{tag}:critic:b{start // self.critic_batch:02d}:a{attempt}",
                    metadata={"kind": "critic_v3", "batch_size": len(batch)},
                )
                rows = _rows(rec.parsed_json, "verdicts")
                if all(f"C{i:02d}" in rows for i in range(1, len(batch) + 1)):
                    break
            for i, threat in enumerate(batch, start=1):
                row = rows.get(f"C{i:02d}")
                if row is None:
                    verdict = {"accepted": False, "reason_code": "PARSE_ERROR", "duplicate": False}
                else:
                    validity = str(row.get("validity", "")).strip().upper()
                    dup = row.get("duplicate")
                    is_dup = dup is True or str(dup).strip().lower() == "true"
                    verdict = {
                        "accepted": validity == "VALID",
                        "reason_code": validity
                        if validity in {"VALID", "IMPOSSIBLE", "GENERIC"}
                        else "GENERIC",
                        "duplicate": bool(is_dup),
                    }
                out.append(verdict)
                if verdict["accepted"] and not verdict["duplicate"]:
                    seen.append(compact_mechanism(threat))
        return out

    def map_threats(
        self, instance: SecurityInstance, threats: list[dict[str, Any]], tag: str
    ) -> list[str | None]:
        valid_ids = instance.oracle_ids
        out: list[str | None] = []
        for start in range(0, len(threats), self.mapper_batch):
            batch = threats[start : start + self.mapper_batch]
            rows: dict[str, dict[str, Any]] = {}
            for attempt in range(2):
                rec = self.client.complete(
                    self.mapper,
                    MAPPER_V3_SYSTEM,
                    mapper_prompt(instance, batch),
                    temperature=0.0,
                    max_tokens=4096,
                    call_tag=f"{tag}:mapper:b{start // self.mapper_batch:03d}:a{attempt}",
                    metadata={"kind": "mapper_v3", "batch_size": len(batch)},
                )
                rows = _rows(rec.parsed_json, "mappings")
                if all(f"M{i:02d}" in rows for i in range(1, len(batch) + 1)):
                    break
            for i in range(1, len(batch) + 1):
                raw = (rows.get(f"M{i:02d}") or {}).get("matched_id")
                mid = str(raw).strip() if raw is not None else None
                out.append(mid if mid in valid_ids else None)
        return out

    def judge_cell(
        self, instance: SecurityInstance, cell: dict[str, Any], tag: str
    ) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, str | None]]]:
        """Critic (round by round, with memory of accepted mechanisms) then mapper.

        Returns `(critic_verdicts, mappings)` keyed by threat ID, in the formats read by
        `rev.data.Judgments` (mapper label under the `primary` slot).
        """
        verdicts: dict[str, dict[str, Any]] = {}
        prior: list[str] = []
        accepted: list[dict[str, Any]] = []
        for rnd in sorted(cell.get("rounds", []), key=lambda r: int(r.get("round_idx", 0))):
            threats = list(rnd.get("threats", []))
            if not threats:
                continue
            res = self.critic_round(instance, threats, prior, f"{tag}:r{rnd.get('round_idx')}")
            for threat, verdict in zip(threats, res, strict=True):
                verdicts[str(threat["id"])] = verdict
                if verdict["accepted"]:
                    accepted.append(threat)
                    if not verdict["duplicate"]:
                        prior.append(compact_mechanism(threat))
        mapped = self.map_threats(instance, accepted, tag) if accepted else []
        mappings = {str(t["id"]): {"primary": oid} for t, oid in zip(accepted, mapped, strict=True)}
        return verdicts, mappings


# ---------------------------------------------------------------------------
# Lenses-neutral: the same five frames, described without ground-truth vocabulary (F05)
# ---------------------------------------------------------------------------
NEUTRAL_LENSES: tuple[tuple[str, str], ...] = (
    (
        "Frame_A_logic",
        "Think like a reviewer of programs, interfaces and message flows: how requests are "
        "issued, checked, routed and answered.",
    ),
    (
        "Frame_B_procedures",
        "Think like a safety analyst: how individually correct actions, their timing and "
        "their feedback can combine into an unsafe outcome.",
    ),
    (
        "Frame_C_site",
        "Think like a facilities manager: the premises, rooms, utilities, and anything that "
        "enters, leaves or radiates from the building.",
    ),
    (
        "Frame_D_parts",
        "Think like a procurement and maintenance lead: where parts and tools come from, "
        "how they are built, shipped, installed, repaired and retired.",
    ),
    (
        "Frame_E_people",
        "Think like an operations manager: staff, roles, hand-offs, exceptions and "
        "day-to-day routines.",
    ),
)
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "they",
        "to",
        "which",
        "with",
        "e",
        "g",
        "i",
    ]
)


def content_words(text: str) -> set[str]:
    """Lower-cased content words with a crude plural/-ing/-ed stem, for vocabulary checks."""
    out = set()
    for w in re.findall(r"[a-z]+", text.lower()):
        if w in _STOPWORDS or len(w) < 3:
            continue
        for suf in ("ing", "ed", "es", "s"):
            if w.endswith(suf) and len(w) - len(suf) >= 4:
                w = w[: -len(suf)]
                break
        out.add(w)
    return out


def neutral_lens_prompt(instance: SecurityInstance, frame: tuple[str, str]) -> str:
    return f"REVIEW FRAME: {frame[1]}\n\n{_base_task_prompt(instance)}"


def run_lenses_neutral(
    client: LLMClient,
    spec: ModelSpec,
    instance: SecurityInstance,
    calls_per_frame: int = 2,
    temperature: float = 0.7,
    tag_prefix: str = "LN",
) -> GeometryRunResult:
    """Two calls under each of the five neutral frames (ten calls)."""
    rounds: list[RoundOutput] = []
    idx = 0
    for frame in NEUTRAL_LENSES:
        prompt = neutral_lens_prompt(instance, frame)
        for rep in range(1, calls_per_frame + 1):
            idx += 1
            rec = client.complete(
                spec,
                SYSTEM_THREAT_ANALYST,
                prompt,
                temperature=temperature,
                max_tokens=8192,
                call_tag=f"{tag_prefix}:{instance.instance_id}:Lenses_neutral:{frame[0]}:rep{rep}",
                metadata={
                    "instance": instance.instance_id,
                    "geometry": "Lenses_neutral",
                    "frame": frame[0],
                    "round": idx,
                },
            )
            threats, ok = _parse_threat_list(rec.parsed_json, idx, frame[0])
            rounds.append(
                RoundOutput(
                    round_idx=idx,
                    lens=frame[0],
                    valid_json=rec.valid_json and ok,
                    threats=threats,
                    prompt_tokens=rec.prompt_tokens,
                    completion_tokens=rec.completion_tokens,
                    cost_usd=rec.cost_usd,
                    raw_text=rec.raw_text,
                )
            )
    return GeometryRunResult(
        instance_id=instance.instance_id,
        model_role=spec.role,
        model_id=spec.model_id,
        geometry="Lenses_neutral",
        rounds=rounds,
    )
