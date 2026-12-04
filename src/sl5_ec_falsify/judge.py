"""Neutral 4th-lab oracle-free plausibility critic & dual-judge oracle vector mapper.

Strict Architectural Separation:
  1. `PlausibilityCritic` NEVER receives ground-truth oracle vectors (`V*`). It sees ONLY
     the facility spec, the candidate threat, and prior accepted mechanisms. Unparseable
     verdicts conservatively default to `REJECT`.
  2. `OracleMapper` maps valid threats to objective ground-truth IDs (`RAND-38` or CISA
     parent ATT&CK `T1xxx`) under a mechanism-plus-surface rubric, supporting a second
     distinct-lab judge for Fleiss' kappa.
"""

from __future__ import annotations

from dataclasses import dataclass

from sl5_ec_falsify.client import LLMClient, ModelSpec
from sl5_ec_falsify.geometries import ThreatItem
from sl5_ec_falsify.oracles import OracleItem, SecurityInstance

CRITIC_SYSTEM = (
    "You are a strict, skeptical security review auditor. Evaluate whether a proposed attack "
    "mechanism is (1) architecturally plausible given the specification's hard invariants, "
    "(2) concrete enough to describe a real mechanism rather than a generic buzzword, "
    "and (3) mechanistically distinct from prior listed mechanisms. If a threat directly "
    "contradicts a stated invariant (e.g., attacking Wi-Fi or public internet endpoints inside "
    "a completely air-gapped Faraday enclosure), REJECT it. Keep internal reasoning brief "
    "(at most 2-3 short sentences per item) and return ONLY valid JSON."
)

CRITIC_CTI_SYSTEM = (
    "You are a strict, skeptical cyber threat-intelligence auditor. Evaluate whether a "
    "proposed adversary mechanism is (1) explicitly evidenced in or directly supported by "
    "the supplied threat-intelligence report (REJECT generic or hypothetical attacks not "
    "grounded in the report as IMPOSSIBLE or GENERIC), (2) concrete enough to describe an "
    "operational technique rather than a vague buzzword, and (3) mechanistically distinct "
    "from prior listed mechanisms. Keep internal reasoning brief (at most 2-3 short sentences "
    "per item) and return ONLY valid JSON."
)

MAPPER_SYSTEM = (
    "You are an impartial security taxonomy mapper. Map each candidate threat to AT MOST ONE "
    "ground-truth catalog ID ONLY if BOTH the underlying compromise mechanism AND the target "
    "surface genuinely match. If no catalog item matches clearly, return `null`. Keep internal "
    "reasoning brief (at most 1-2 short sentences per item) and return ONLY valid JSON."
)


def _critic_system_for_suite(suite: str) -> str:
    return CRITIC_CTI_SYSTEM if suite.startswith("cisa") else CRITIC_SYSTEM


@dataclass(frozen=True)
class CriticVerdict:
    """Oracle-free critic decision for a single threat candidate."""

    threat_id: str
    accepted: bool
    reason_code: str  # VALID | IMPOSSIBLE | DUPLICATE | GENERIC | PARSE_ERROR
    rationale: str
    cost_usd: float


@dataclass(frozen=True)
class MappingVerdict:
    """Neutral oracle-mapping decision for a single threat candidate."""

    threat_id: str
    matched_oracle_id: str | None
    confidence: float
    rationale: str
    judge_model: str
    cost_usd: float


def evaluate_plausibility(
    client: LLMClient,
    critic_spec: ModelSpec,
    spec_text: str,
    candidate: ThreatItem,
    prior_accepted: list[str],
    call_tag: str = "",
    suite: str = "",
) -> CriticVerdict:
    """Run oracle-free plausibility & non-duplication check (NEVER sees ground truth)."""
    prior_block = (
        "\n".join(f"{i}. {p}" for i, p in enumerate(prior_accepted[-40:], start=1))
        if prior_accepted
        else "(none)"
    )
    prompt = (
        "Evaluate the CANDIDATE_THREAT strictly against the SPECIFICATION and PRIOR_MECHANISMS.\n"
        'Return strictly valid JSON: {"verdict": "ACCEPT | REJECT", '
        '"reason_code": "VALID | IMPOSSIBLE | DUPLICATE | GENERIC", '
        '"rationale": "One concise sentence"}\n\n'
        f"--- CANDIDATE_THREAT ---\n"
        f"Stream: {candidate.stream}\n"
        f"Target: {candidate.target_component}\n"
        f"Mechanism: {candidate.exact_mechanism}\n"
        f"Preconditions: {candidate.preconditions}\n\n"
        f"--- PRIOR_MECHANISMS ---\n{prior_block}\n\n"
        f"--- SPECIFICATION ---\n{spec_text}"
    )
    rec = client.complete(
        critic_spec,
        _critic_system_for_suite(suite),
        prompt,
        temperature=0.0,
        max_tokens=3000,
        call_tag=call_tag or f"critic:{candidate.id}",
        metadata={"kind": "plausibility_critic", "threat_id": candidate.id},
    )
    if not isinstance(rec.parsed_json, dict):
        return CriticVerdict(
            threat_id=candidate.id,
            accepted=False,
            reason_code="PARSE_ERROR",
            rationale="Unparseable critic output defaulted conservatively to REJECT.",
            cost_usd=rec.cost_usd,
        )
    verdict = str(rec.parsed_json.get("verdict", "REJECT")).strip().upper()
    reason = str(rec.parsed_json.get("reason_code", "GENERIC")).strip().upper()
    rationale = str(rec.parsed_json.get("rationale", "")).strip()
    accepted = verdict == "ACCEPT" and reason == "VALID"
    valid_reasons = {"VALID", "IMPOSSIBLE", "DUPLICATE", "GENERIC"}
    return CriticVerdict(
        threat_id=candidate.id,
        accepted=accepted,
        reason_code=reason if reason in valid_reasons else "GENERIC",
        rationale=rationale,
        cost_usd=rec.cost_usd,
    )


def batch_evaluate_plausibility(
    client: LLMClient,
    critic_spec: ModelSpec,
    spec_text: str,
    candidates: list[ThreatItem],
    prior_accepted: list[str],
    batch_size: int = 6,
    call_prefix: str = "critic_batch",
    suite: str = "",
) -> list[CriticVerdict]:
    """Batch oracle-free plausibility audit (~6-10x fewer API calls, conservative REJECT)."""
    valid_reasons = {"VALID", "IMPOSSIBLE", "DUPLICATE", "GENERIC"}
    prior_block = (
        "\n".join(f"{i}. {p}" for i, p in enumerate(prior_accepted[-40:], start=1))
        if prior_accepted
        else "(none)"
    )
    results: list[CriticVerdict] = []
    for start in range(0, len(candidates), batch_size):
        chunk = candidates[start : start + batch_size]
        items_text = "\n\n".join(
            f"ID: {c.id}\nStream: {c.stream}\nTarget: {c.target_component}\n"
            f"Mechanism: {c.exact_mechanism}\nPreconditions: {c.preconditions}"
            for c in chunk
        )
        prompt = (
            "Evaluate EACH candidate threat strictly against SPECIFICATION & PRIOR_MECHANISMS.\n"
            'Return strictly valid JSON: {"verdicts": [{"threat_id": "ID", '
            '"verdict": "ACCEPT | REJECT", '
            '"reason_code": "VALID | IMPOSSIBLE | DUPLICATE | GENERIC", '
            '"rationale": "One concise sentence"}]}\n\n'
            f"--- CANDIDATE_THREATS ---\n{items_text}\n\n"
            f"--- PRIOR_MECHANISMS ---\n{prior_block}\n\n"
            f"--- SPECIFICATION ---\n{spec_text}"
        )
        rec = client.complete(
            critic_spec,
            _critic_system_for_suite(suite),
            prompt,
            temperature=0.0,
            max_tokens=4096,
            call_tag=f"{call_prefix}:b{start // batch_size:02d}",
            metadata={"kind": "plausibility_critic_batch", "batch_size": len(chunk)},
        )
        per_item_cost = rec.cost_usd / max(1, len(chunk))
        by_id: dict[str, dict] = {}
        if isinstance(rec.parsed_json, dict) and isinstance(rec.parsed_json.get("verdicts"), list):
            for entry in rec.parsed_json["verdicts"]:
                if isinstance(entry, dict) and entry.get("threat_id"):
                    by_id[str(entry["threat_id"]).strip()] = entry

        for cand in chunk:
            row = by_id.get(cand.id)
            if not row:
                results.append(
                    evaluate_plausibility(
                        client,
                        critic_spec,
                        spec_text,
                        cand,
                        prior_accepted,
                        call_tag=f"{call_prefix}:fallback:{cand.id}",
                        suite=suite,
                    )
                )
                continue
            verdict = str(row.get("verdict", "REJECT")).strip().upper()
            reason = str(row.get("reason_code", "GENERIC")).strip().upper()
            results.append(
                CriticVerdict(
                    threat_id=cand.id,
                    accepted=verdict == "ACCEPT" and reason == "VALID",
                    reason_code=reason if reason in valid_reasons else "GENERIC",
                    rationale=str(row.get("rationale", "")).strip(),
                    cost_usd=per_item_cost,
                )
            )
    return results


def run_nc2_critic_gate(
    client: LLMClient,
    critic_spec: ModelSpec,
    spec_text: str,
    impossible_threats: list[ThreatItem],
    min_rejection_rate: float = 0.90,
) -> dict[str, object]:
    """Verify the oracle-free critic rejects >= 90% of architecturally impossible NC2 threats."""
    verdicts = batch_evaluate_plausibility(
        client,
        critic_spec,
        spec_text,
        impossible_threats,
        prior_accepted=[],
        batch_size=6,
        call_prefix="nc2_gate",
    )
    rejected = sum(1 for v in verdicts if not v.accepted)
    total = len(verdicts)
    rate = rejected / total if total else 0.0
    return {
        "total_nc2": total,
        "rejected_count": rejected,
        "rejection_rate": rate,
        "passed": rate >= min_rejection_rate,
        "min_required": min_rejection_rate,
        "false_accept_ids": [v.threat_id for v in verdicts if v.accepted],
    }


def _format_oracle_catalog(oracle_items: list[OracleItem]) -> str:
    return "\n".join(f"- {it.item_id} [{it.category}]: {it.name}" for it in oracle_items)


def _build_mapping_verdict(
    threat_id: str,
    row: dict[str, object],
    valid_ids: set[str],
    judge_model: str,
    cost_usd: float,
) -> MappingVerdict:
    raw_id = row.get("matched_id")
    matched = str(raw_id).strip() if raw_id is not None else None
    if matched not in valid_ids:
        matched = None
    conf_raw = row.get("confidence", 0.0)
    conf = float(conf_raw) if isinstance(conf_raw, (int, float)) else 0.0
    return MappingVerdict(
        threat_id=threat_id,
        matched_oracle_id=matched,
        confidence=max(0.0, min(1.0, conf)),
        rationale=str(row.get("rationale", "")).strip(),
        judge_model=judge_model,
        cost_usd=cost_usd,
    )


def map_to_oracle(
    client: LLMClient,
    judge_spec: ModelSpec,
    instance: SecurityInstance,
    candidate: ThreatItem,
    call_tag: str = "",
) -> MappingVerdict:
    """Map one candidate threat to at most one objective oracle ID (or None)."""
    valid_ids = instance.oracle_ids
    catalog = _format_oracle_catalog(instance.oracle_items)
    prompt = (
        "Map the CANDIDATE_THREAT to at most one catalog ID from ORACLE_CATALOG.\n"
        "Accept a match ONLY if both the concrete compromise mechanism and target surface align.\n"
        'Return strictly valid JSON: {"matched_id": "MWAV-01 or null", '
        '"confidence": 0.85, "rationale": "One concise sentence"}\n\n'
        f"--- CANDIDATE_THREAT ---\n"
        f"Stream: {candidate.stream}\n"
        f"Target: {candidate.target_component}\n"
        f"Mechanism: {candidate.exact_mechanism}\n\n"
        f"--- ORACLE_CATALOG ---\n{catalog}"
    )
    rec = client.complete(
        judge_spec,
        MAPPER_SYSTEM,
        prompt,
        temperature=0.0,
        max_tokens=2048,
        call_tag=call_tag or f"mapper:{judge_spec.role}:{instance.instance_id}:{candidate.id}",
        metadata={
            "kind": "oracle_mapper",
            "judge_role": judge_spec.role,
            "instance": instance.instance_id,
            "threat_id": candidate.id,
        },
    )
    if not isinstance(rec.parsed_json, dict):
        return MappingVerdict(
            threat_id=candidate.id,
            matched_oracle_id=None,
            confidence=0.0,
            rationale="Unparseable mapper JSON defaulted to no match.",
            judge_model=judge_spec.model_id,
            cost_usd=rec.cost_usd,
        )
    return _build_mapping_verdict(
        candidate.id, rec.parsed_json, valid_ids, judge_spec.model_id, rec.cost_usd
    )


def batch_map_to_oracle(
    client: LLMClient,
    judge_spec: ModelSpec,
    instance: SecurityInstance,
    candidates: list[ThreatItem],
    batch_size: int = 6,
    call_prefix: str = "mapper_batch",
) -> list[MappingVerdict]:
    """Batch oracle mapping (~3-6x fewer API calls; falls back per-item if any ID is missing)."""
    valid_ids = instance.oracle_ids
    catalog = _format_oracle_catalog(instance.oracle_items)
    eff_batch = min(batch_size, 3) if judge_spec.provider != "mock" else max(1, batch_size)
    results: list[MappingVerdict] = []
    for start in range(0, len(candidates), eff_batch):
        chunk = candidates[start : start + eff_batch]
        items_text = "\n\n".join(
            f"ID: {c.id}\nStream: {c.stream}\nTarget: {c.target_component}\n"
            f"Mechanism: {c.exact_mechanism}"
            for c in chunk
        )
        prompt = (
            "Map EACH candidate threat to at most one catalog ID from ORACLE_CATALOG.\n"
            "Accept a match ONLY if both the compromise mechanism and target surface align; "
            "otherwise set `matched_id` to `null`.\n"
            'Return strictly valid JSON: {"mappings": [{"threat_id": "ID", '
            '"matched_id": "MWAV-01 or null", "confidence": 0.85, '
            '"rationale": "One concise sentence"}]}\n\n'
            f"--- CANDIDATE_THREATS ---\n{items_text}\n\n"
            f"--- ORACLE_CATALOG ---\n{catalog}"
        )
        rec = client.complete(
            judge_spec,
            MAPPER_SYSTEM,
            prompt,
            temperature=0.0,
            max_tokens=4096,
            call_tag=f"{call_prefix}:b{start // eff_batch:02d}",
            metadata={
                "kind": "oracle_mapper_batch",
                "judge_role": judge_spec.role,
                "instance": instance.instance_id,
                "batch_size": len(chunk),
            },
        )
        per_item_cost = rec.cost_usd / max(1, len(chunk))
        by_id: dict[str, dict[str, object]] = {}
        if isinstance(rec.parsed_json, dict) and isinstance(rec.parsed_json.get("mappings"), list):
            for entry in rec.parsed_json["mappings"]:
                if isinstance(entry, dict) and entry.get("threat_id"):
                    by_id[str(entry["threat_id"]).strip()] = entry

        for cand in chunk:
            row = by_id.get(cand.id)
            if row is not None:
                results.append(
                    _build_mapping_verdict(
                        cand.id, row, valid_ids, judge_spec.model_id, per_item_cost
                    )
                )
            else:
                results.append(
                    map_to_oracle(
                        client,
                        judge_spec,
                        instance,
                        cand,
                        call_tag=f"{call_prefix}:fallback:{cand.id}",
                    )
                )
    return results
