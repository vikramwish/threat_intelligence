"""Recover disambiguated seed2/seed3 mappings & critic verdicts for `exp_e3`.

Why this exists:
  In the initial overnight `exp_e3` run, both `*_seed2.json` and `*_seed3.json` stored
  `geometry="G1"|"G2"|"G3"` without a `_seed{2,3}` suffix. `cli.cmd_map` evaluated ALL 60
  cells (so every Perplexity critic + GLM + DeepSeek response is already cached on disk under
  its SHA-256 `(call_tag, user_prompt)` key in `results/cache/`), but overwrote the 30 shared
  keys in `mappings.json` / `critic_verdicts.json`.

This script replays `_map_single_cell` with the exact original `call_prefix` so all 60 cells
hit the local disk cache (0 API calls in the common case) and persists disambiguated outputs
to `mappings_seeded.json` and `critic_verdicts_seeded.json` without mutating existing files.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import yaml

from sl5_ec_falsify import cli
from sl5_ec_falsify.analysis import _NON_CELL_NAMES, load_instance_lookup
from sl5_ec_falsify.client import LLMClient
from sl5_ec_falsify.geometries import ThreatItem

ROOT = Path(__file__).resolve().parents[1]
SEED_RE = re.compile(r"_seed(\d+)$")


class _TrackingClient:
    """Thin proxy over `LLMClient` that counts disk cache hits vs live API calls."""

    def __init__(self, inner: LLMClient, *, cache_only: bool = False) -> None:
        self._inner = inner
        self._cache_only = cache_only
        self.cache_hits = 0
        self.live_calls = 0

    def complete(self, *args: Any, **kwargs: Any) -> Any:
        if self._cache_only:
            spec, sys_p, usr_p = args[0], args[1], args[2]
            temp = float(kwargs.get("temperature", 0.7))
            max_tok = int(kwargs.get("max_tokens", 6000))
            tag = str(kwargs.get("call_tag", ""))
            key = self._inner._compute_cache_key(spec, sys_p, usr_p, temp, max_tok, tag)
            hit = self._inner._try_load_cached(self._inner.cache_dir / f"{key}.json", key, spec)
            if hit is None:
                raise RuntimeError(f"Cache miss in --cache-only mode for call_tag={tag!r}")
            self.cache_hits += 1
            return hit
        rec = self._inner.complete(*args, **kwargs)
        if rec.cached:
            self.cache_hits += 1
        else:
            self.live_calls += 1
        return rec


def recover_e3_seeded_mappings(
    run_dir: Path,
    *,
    cache_only: bool = False,
    batch_size: int = 6,
) -> dict[str, Any]:
    """Replay `exp_e3` mapping from disk cache into disambiguated `*_seed{2,3}` keys."""
    cfg_path = run_dir / "config_frozen.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    judge_cfg = cfg.get("judge") or {}
    critic_key = str(judge_cfg.get("critic") or "perplexity_deepseek")
    primary_key = str(judge_cfg.get("primary_mapper") or "perplexity_glm")
    secondary_key = str(judge_cfg.get("secondary_judge") or "perplexity_deepseek")

    specs = cli._default_specs()
    instances = load_instance_lookup()
    raw_client = LLMClient(run_dir=run_dir, use_cache=True, allow_fallbacks=False)
    tracker = _TrackingClient(raw_client, cache_only=cache_only)

    mappings_out = run_dir / "mappings_seeded.json"
    critics_out = run_dir / "critic_verdicts_seeded.json"
    mappings: dict[str, Any] = {}
    critics: dict[str, Any] = {}

    skip_names = _NON_CELL_NAMES | {"mappings_seeded.json", "critic_verdicts_seeded.json"}
    cell_files = sorted(p for p in run_dir.glob("*.json") if p.name not in skip_names)

    recovered = 0
    for path in cell_files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not {"instance_id", "geometry", "rounds"}.issubset(
            payload
        ):
            continue
        inst_id = str(payload["instance_id"])
        inst = instances.get(inst_id)
        if inst is None:
            continue
        mrole = str(payload.get("model_role", ""))
        raw_geom = str(payload["geometry"])
        base_geom = SEED_RE.sub("", raw_geom)
        seed_m = SEED_RE.search(path.stem)
        seeded_key = (
            f"{inst_id}:{mrole}:{base_geom}_seed{seed_m.group(1)}"
            if seed_m
            else f"{inst_id}:{mrole}:{raw_geom}"
        )
        legacy_prefix = f"{inst_id}:{mrole}:{raw_geom}"
        threats = [
            ThreatItem.model_validate(t)
            for rnd in payload.get("rounds", [])
            for t in rnd.get("threats", [])
        ]
        if not threats:
            continue
        _ck, _nt, c_dict, cell_map = cli._map_single_cell(
            tracker,  # type: ignore[arg-type]
            specs,
            specs[critic_key],
            [primary_key, secondary_key],
            legacy_prefix,
            inst,
            threats,
            batch_size,
            parallel_streams=False,
        )
        critics[seeded_key] = c_dict
        mappings[seeded_key] = cell_map
        recovered += 1

    mappings_out.write_text(json.dumps(mappings, indent=2), encoding="utf-8")
    critics_out.write_text(json.dumps(critics, indent=2), encoding="utf-8")
    return {
        "run_dir": str(run_dir),
        "cells_recovered": recovered,
        "cache_hits": tracker.cache_hits,
        "live_calls": tracker.live_calls,
        "mappings_path": str(mappings_out),
        "critics_path": str(critics_out),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Recover E3 seed2/seed3 mappings from cache")
    parser.add_argument("--run-dir", default=str(ROOT / "results" / "runs" / "exp_e3"))
    parser.add_argument(
        "--cache-only",
        action="store_true",
        help="Fail immediately if any batch misses the local disk cache",
    )
    args = parser.parse_args()
    summary = recover_e3_seeded_mappings(Path(args.run_dir), cache_only=args.cache_only)
    print(
        f"Recovered {summary['cells_recovered']} seeded E3 cells "
        f"(cache_hits={summary['cache_hits']}, live_calls={summary['live_calls']}) "
        f"-> {summary['mappings_path']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
