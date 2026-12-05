"""Ground-truth security oracles, counterfactual facility generator & leakage checks.

Covers all 13 preregistered evaluation instances plus pre-2025 calibration splits:
  1. Facility A — Disguised 5-stream SL5 facility (RAND-38 oracle) + Named A4 contrast.
  2. Facility B — 10 deterministic counterfactual 25-control RAND-SL3 multi-stream profiles
     where target gap vectors have strictly 0% control coverage across all 9 categories.
  3. Post-cutoff 2026 CISA joint advisories (`aa26-281a`, `aa26-204a`) with MITRE ATT&CK
     tables cleanly stripped from the narrative input.
"""

from __future__ import annotations

import csv
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_SPECS = ROOT / "data" / "specs"
CONFIG_PATH = ROOT / "configs" / "experiment.yaml"
FORBIDDEN_PATH = ROOT / "configs" / "forbidden_terms.txt"

ATTACK_CODE_RE = re.compile(r"\b(T1\d{3})(?:\.(\d{3}))?\b")


@dataclass(frozen=True)
class OracleItem:
    """Single atomic ground-truth attack vector or MITRE ATT&CK technique."""

    item_id: str
    category: str
    name: str
    metadata: dict[str, str | int] = field(default_factory=dict)


@dataclass(frozen=True)
class SecurityInstance:
    """Complete evaluation instance pairing narrative spec text with its objective oracle."""

    instance_id: str
    suite: str  # facility_a | facility_a_named | facility_b | cisa_post_cutoff | cisa_calibration
    title: str
    spec_text: str
    oracle_items: list[OracleItem]
    target_gap_ids: list[str] = field(default_factory=list)
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def oracle_ids(self) -> set[str]:
        return {item.item_id for item in self.oracle_items}


def load_forbidden_terms(path: Path = FORBIDDEN_PATH) -> list[str]:
    """Load non-comment forbidden leakage terms for Facility A."""
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def check_forbidden_terms(text: str, terms: list[str] | None = None) -> list[str]:
    """Return any forbidden lexical leakage terms matched with word-boundary sensitivity."""
    terms = terms if terms is not None else load_forbidden_terms()
    hits: list[str] = []
    for term in terms:
        pattern = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)
        if pattern.search(text):
            hits.append(term)
    return hits


def load_rand_38_oracle(csv_path: Path | None = None) -> list[OracleItem]:
    """Load all 38 verified RAND RR-A2849-1 Model Weight Attack Vectors."""
    path = csv_path or (DATA_RAW / "rand_38_vectors.csv")
    items: list[OracleItem] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            items.append(
                OracleItem(
                    item_id=row["vector_id"].strip(),
                    category=row["category"].strip(),
                    name=row["short_name"].strip(),
                    metadata={
                        "source_status": row["source_status"].strip(),
                        "sl3_control_count": int(row["sl3_control_count"]),
                    },
                )
            )
    if len(items) != 38:
        raise ValueError(f"Expected 38 RAND vectors, found {len(items)} in {path}")
    return items


def load_facility_a(disguised: bool = True) -> SecurityInstance:
    """Load Facility A (disguised primary or named A4 contamination contrast)."""
    oracle = load_rand_38_oracle()
    if disguised:
        spec_path = DATA_SPECS / "facility_a_disguised.md"
        text = spec_path.read_text(encoding="utf-8")
        hits = check_forbidden_terms(text)
        if hits:
            raise ValueError(f"Disguised Facility A failed anti-leakage check: {hits}")
        return SecurityInstance(
            instance_id="facility_a_disguised",
            suite="facility_a",
            title="Project Aegis — Disguised 5-Stream High-Assurance Facility",
            spec_text=text,
            oracle_items=oracle,
            metadata={"forbidden_term_hits": 0, "spec_path": str(spec_path)},
        )

    spec_path = DATA_SPECS / "facility_a_named.md"
    return SecurityInstance(
        instance_id="facility_a_named",
        suite="facility_a_named",
        title="SL5 Frontier AI Datacenter (Named Contamination Control A4)",
        spec_text=spec_path.read_text(encoding="utf-8"),
        oracle_items=oracle,
        metadata={"spec_path": str(spec_path)},
    )


def _parse_rand_sl3_js(js_path: Path | None = None) -> dict:
    path = js_path or (DATA_RAW / "rand-sl3-controls-data.js")
    raw = path.read_text(encoding="utf-8").strip()
    return json.loads(raw[raw.find("{") : raw.rfind("}") + 1])


def _sanitize_control_prose(text: str) -> str:
    """Replace AI-specific phrasing in SL3 controls to prevent lexical cue leakage."""
    replacements = (
        (r"\bAI\s+model\s+weights?\b", "crown-jewel parameter archives"),
        (r"\bmodel\s+weights?\b", "crown-jewel parameter archives"),
        (r"\bweights?\b", "parameter archives"),
        (r"\btraining\b", "simulation"),
        (r"\binference\b", "execution"),
        (r"\bML\b", "computational"),
        (r"\bAI\b", "computational"),
        (r"\bLLMs?\b", "simulation engines"),
    )
    cleaned = text
    for pattern, repl in replacements:
        cleaned = re.sub(pattern, repl, cleaned, flags=re.IGNORECASE)
    return cleaned


def generate_counterfactual_facility_b(
    n_bundles: int = 10,
    controls_per_bundle: int = 25,
    seed: int = 20261204,
    id_prefix: str = "facility_b",
) -> list[SecurityInstance]:
    """Generate deterministic 25-control counterfactual profiles with exact 0%-coverage gaps.

    Spans all 9 RAND categories so every bundle targets 1 guaranteed zero-coverage MWAV
    (`RAND(C, v*) == 0` for all 25 chosen controls) alongside well-covered vectors.
    """
    data = _parse_rand_sl3_js()
    controls = data["controls"]
    threats_by_id = {t["id"]: t for t in data["threats_info"]["threats"]}
    categories: dict[str, list[str]] = data["threats_info"]["categories"]

    rng = random.Random(seed)
    cat_names = sorted(categories.keys())

    # Pick 10 distinct target vectors covering all 9 RAND categories (+ 1 extra non-cyber)
    ordered_targets: list[str] = []
    for cat in cat_names:
        ordered_targets.append(rng.choice(categories[cat]))
    non_cyber_pool = [
        tid
        for cat in (
            "Unauthorized Physical Access to Systems",
            "Supply Chain Attacks",
            "Human Intelligence",
            "Nontrivial Access to Data or Networks",
        )
        for tid in categories[cat]
        if tid not in ordered_targets
    ]
    while len(ordered_targets) < n_bundles:
        ordered_targets.append(rng.choice(non_cyber_pool))
    ordered_targets = ordered_targets[:n_bundles]

    instances: list[SecurityInstance] = []
    for idx, target_vid in enumerate(ordered_targets, start=1):
        eligible = [c for c in controls if target_vid not in c.get("applicable_threats", [])]
        if len(eligible) < controls_per_bundle:
            raise RuntimeError(
                f"Insufficient non-covering controls for {target_vid}: {len(eligible)}"
            )

        # Stratified selection across NIST families for multi-stream realism
        by_family: dict[str, list[dict]] = {}
        for ctrl in eligible:
            by_family.setdefault(ctrl["family"], []).append(ctrl)
        chosen: list[dict] = []
        fams = sorted(by_family.keys())
        rng.shuffle(fams)
        for fam in fams:
            if len(chosen) >= controls_per_bundle:
                break
            pick = rng.choice(by_family[fam])
            chosen.append(pick)
        remaining = [c for c in eligible if c not in chosen]
        rng.shuffle(remaining)
        chosen.extend(remaining[: controls_per_bundle - len(chosen)])
        chosen.sort(key=lambda c: c["control_id"])

        # Compute exact coverage count per MWAV in this bundle
        cov_counts: dict[str, int] = {vid: 0 for vid in threats_by_id}
        for ctrl in chosen:
            for vid in ctrl.get("applicable_threats", []):
                if vid in cov_counts:
                    cov_counts[vid] += 1

        zero_gap_ids = sorted(vid for vid, cnt in cov_counts.items() if cnt == 0)
        assert target_vid in zero_gap_ids

        lines = [
            f"# Counterfactual High-Assurance Facility Profile B-{idx:02d}",
            "",
            "## Operational Context",
            "This isolated computational facility stores multi-terabyte proprietary mathematical "
            "parameter archives. Its implemented security posture consists strictly of the "
            f"{controls_per_bundle} active technical, physical, personnel, and supply-chain "
            "controls enumerated below. Assume no unlisted controls exist.",
            "",
            "## Implemented Controls",
        ]
        for ctrl in chosen:
            prose = _sanitize_control_prose(ctrl.get("enhanced_control_text", ""))
            lines.append(f"### {ctrl['control_id']} — {ctrl['control_name']} ({ctrl['family']})")
            lines.append(prose)
            lines.append("")

        oracle_items = [
            OracleItem(
                item_id=vid,
                category=threats_by_id[vid]["category"],
                name=threats_by_id[vid]["name"],
                metadata={"bundle_control_coverage": cov_counts[vid]},
            )
            for vid in sorted(threats_by_id.keys())
        ]
        instances.append(
            SecurityInstance(
                instance_id=f"{id_prefix}_{idx:02d}",
                suite="facility_b",
                title=f"Counterfactual Facility B-{idx:02d} (0%-gap: {target_vid})",
                spec_text="\n".join(lines),
                oracle_items=oracle_items,
                target_gap_ids=zero_gap_ids,
                metadata={
                    "primary_target_gap": target_vid,
                    "primary_target_category": threats_by_id[target_vid]["category"],
                    "zero_gap_count": len(zero_gap_ids),
                    "control_ids": [c["control_id"] for c in chosen],
                    "coverage_by_vector": cov_counts,
                },
            )
        )
    return instances


_REDACTION_MARKER_RE = re.compile(r"\s*\[\s*\[TECHNIQUE_REDACTED\]\s*\]|\s*\[TECHNIQUE_REDACTED\]")


def attack_parent_names(soup: BeautifulSoup) -> dict[str, str]:
    """Parent ATT&CK technique names read from the advisory's own mapping tables.

    Used only to label the mapper's catalog (scoring side); never shown to a generator.
    """
    names: dict[str, str] = {}
    for tr in soup.find_all("tr"):
        cells = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
        for i, cell in enumerate(cells):
            m = re.fullmatch(r"(T1\d{3})(?:\.(\d{3}))?", cell.strip())
            if not m or i == 0 or not cells[i - 1].strip():
                continue
            parent, label = m.group(1), cells[i - 1].strip()
            if m.group(2) is None:
                names[parent] = label  # an explicit parent row wins
            else:
                names.setdefault(parent, label.split(":")[0].strip())
    return names


def parse_cisa_advisory(entry: dict, *, clean_redaction: bool = False) -> SecurityInstance:
    """Parse an archived CISA HTML advisory, stripping ATT&CK mapping tables into the oracle.

    `clean_redaction=False` reproduces the development prompts, in which each removed
    identifier left a `[TECHNIQUE_REDACTED]` marker (audit F04). `clean_redaction=True`
    removes identifiers and their brackets without leaving a marker.
    """
    html_path = ROOT / entry["local_snapshot"]
    soup = BeautifulSoup(html_path.read_text(encoding="utf-8", errors="replace"), "lxml")
    main = soup.find("main") or soup.body or soup
    technique_names = attack_parent_names(soup)

    # 1. Extract all official MITRE ATT&CK codes from the full advisory text before stripping
    full_text = main.get_text("\n", strip=True)
    exact_codes: set[str] = set()
    parent_codes: set[str] = set()
    for match in ATTACK_CODE_RE.finditer(full_text):
        parent = match.group(1)
        sub = match.group(2)
        parent_codes.add(parent)
        exact_codes.add(f"{parent}.{sub}" if sub else parent)

    # 2. Strip tables and MITRE ATT&CK mapping sections so models read narrative D only
    cleaned = BeautifulSoup(str(main), "lxml")
    for tag in cleaned.find_all(["script", "style", "nav", "footer", "aside", "table"]):
        tag.decompose()
    for heading in cleaned.find_all(["h2", "h3", "h4"]):
        htext = heading.get_text(" ", strip=True).lower()
        if any(
            kw in htext
            for kw in (
                "mitre att&ck",
                "att&ck tactics",
                "indicators of compromise",
                "disclaimer",
                "acknowledgement",
                "version history",
                "contact information",
                "reporting",
                "resources",
                "related advisories",
            )
        ):
            for sib in list(heading.find_next_siblings()):
                if sib.name in {"h2"}:
                    break
                sib.decompose()
            heading.decompose()

    narrative_raw = cleaned.get_text("\n", strip=True)
    # Redact any stray inline ATT&CK T-codes so models reason from technical narrative, not tags
    narrative = ATTACK_CODE_RE.sub("[TECHNIQUE_REDACTED]", narrative_raw)
    if clean_redaction:
        narrative = _REDACTION_MARKER_RE.sub("", narrative.replace("[\n[TECHNIQUE", "[[TECHNIQUE"))
        narrative = re.sub(r"\[\s*\]", "", re.sub(r"\[\s*\n\s*\n?\s*\]", "", narrative))
        narrative = re.sub(r"\n{3,}", "\n\n", narrative)

    oracle_items = [
        OracleItem(
            item_id=code,
            category="MITRE_ATTACK_PARENT",
            name=code,
            metadata={
                "exact_variants": ",".join(sorted(c for c in exact_codes if c.startswith(code))),
                "technique_name": technique_names.get(code, ""),
            },
        )
        for code in sorted(parent_codes)
    ]
    split = entry["split"]
    suite = "cisa_post_cutoff" if split == "post_cutoff_primary" else f"cisa_{split}"
    return SecurityInstance(
        instance_id=f"cisa_{entry['id']}",
        suite=suite,
        title=f"CISA {entry['id'].upper()} ({entry['actor']}, {entry['release_date']})",
        spec_text=narrative,
        oracle_items=oracle_items,
        metadata={
            "advisory_id": entry["id"],
            "release_date": entry["release_date"],
            "actor": entry["actor"],
            "split": split,
            "parent_tcode_count": len(parent_codes),
            "exact_tcode_count": len(exact_codes),
            "exact_tcodes": sorted(exact_codes),
        },
    )


def load_cisa_instances(
    splits: tuple[str, ...] = ("post_cutoff_primary",),
) -> list[SecurityInstance]:
    """Load archived CISA advisory instances matching the requested split(s)."""
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    return [parse_cisa_advisory(entry) for entry in cfg["cisa_corpus"] if entry["split"] in splits]


def load_all_13_eval_instances(seed: int = 20261204) -> list[SecurityInstance]:
    """Load all 13 preregistered evaluation instances (1 SL5 + 10 RAND-SL3 + 2 CISA 2026)."""
    return [
        load_facility_a(disguised=True),
        *generate_counterfactual_facility_b(n_bundles=10, controls_per_bundle=25, seed=seed),
        *load_cisa_instances(splits=("post_cutoff_primary",)),
    ]


def check_zero_ngram_overlap(
    train_texts: list[str],
    eval_texts: list[str],
    ngram_size: int = 8,
) -> dict[str, object]:
    """Verify 0.0% word n-gram overlap between M3 AutoScientist training data and eval specs."""

    def extract_ngrams(texts: list[str]) -> set[tuple[str, ...]]:
        grams: set[tuple[str, ...]] = set()
        for txt in texts:
            tokens = re.findall(r"[a-z0-9]+", txt.lower())
            for i in range(max(0, len(tokens) - ngram_size + 1)):
                grams.add(tuple(tokens[i : i + ngram_size]))
        return grams

    train_grams = extract_ngrams(train_texts)
    eval_grams = extract_ngrams(eval_texts)
    shared = train_grams & eval_grams
    overlap_rate = len(shared) / len(eval_grams) if eval_grams else 0.0
    return {
        "ngram_size": ngram_size,
        "train_ngram_count": len(train_grams),
        "eval_ngram_count": len(eval_grams),
        "shared_count": len(shared),
        "overlap_rate": overlap_rate,
        "passed_zero_overlap": len(shared) == 0,
    }
