"""FW2: coverage-seeking adaptive elicitation with an oracle-free reward.

A session spends a fixed call budget on one instance. Before each call the policy picks a
frame (the Repeat prompt, the Probe follow-up, or one of the five neutral frames) and a model
by factorised Thompson sampling. The reward of a call is the number of mechanisms that the
critic judges valid and not a duplicate of anything it has already accepted in the session.
The critic never sees the oracle, so neither does the policy; the oracle is used afterwards,
only to score recall.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sl5_ec_falsify.client import LLMClient, ModelSpec
from sl5_ec_falsify.geometries import (
    SYSTEM_THREAT_ANALYST,
    _base_task_prompt,
    _g2_followup_prompt,
    _parse_threat_list,
)
from sl5_ec_falsify.oracles import SecurityInstance
from sl5_ec_falsify.rev.pipeline import (
    NEUTRAL_LENSES,
    Judge,
    compact_mechanism,
    neutral_lens_prompt,
)

FRAMES: tuple[str, ...] = ("repeat", "probe", *(name for name, _ in NEUTRAL_LENSES))
MODELS: tuple[str, ...] = ("M1", "M2")
PRIOR_SHAPE = 2.0  # Gamma prior on the expected reward of an arm: mean 4, weak
PRIOR_RATE = 0.5


@dataclass
class GammaArm:
    """Gamma-Poisson posterior for the expected number of new mechanisms per call."""

    total: float = 0.0
    pulls: int = 0

    def sample(self, rng: np.random.Generator) -> float:
        return float(rng.gamma(PRIOR_SHAPE + self.total, 1.0 / (PRIOR_RATE + self.pulls)))

    def update(self, reward: float) -> None:
        self.total += reward
        self.pulls += 1


@dataclass
class ThompsonPolicy:
    """Factorised Thompson sampling: one posterior per frame and one per model."""

    seed: int
    frames: dict[str, GammaArm] = field(default_factory=lambda: {f: GammaArm() for f in FRAMES})
    models: dict[str, GammaArm] = field(default_factory=lambda: {m: GammaArm() for m in MODELS})

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def choose(self) -> tuple[str, str]:
        frame = max(self.frames, key=lambda f: self.frames[f].sample(self.rng))
        model = max(self.models, key=lambda m: self.models[m].sample(self.rng))
        return frame, model

    def update(self, frame: str, model: str, reward: float) -> None:
        self.frames[frame].update(reward)
        self.models[model].update(reward)


def session_seed(instance_id: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{instance_id}".encode()).hexdigest()
    return int(digest[:8], 16)


def frame_prompt(instance: SecurityInstance, frame: str, proposed: list[str]) -> str:
    if frame == "repeat" or (frame == "probe" and not proposed):
        return _base_task_prompt(instance)
    if frame == "probe":
        return _g2_followup_prompt(instance, proposed)
    return neutral_lens_prompt(instance, next(f for f in NEUTRAL_LENSES if f[0] == frame))


def run_adaptive_session(
    client: LLMClient,
    judge: Judge,
    gen_specs: dict[str, ModelSpec],
    instance: SecurityInstance,
    *,
    calls: int = 20,
    seed: int = 20261206,
    temperature: float = 0.7,
    tag_prefix: str = "AD",
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Run one adaptive session; returns (cell dict, critic verdicts by threat ID)."""
    policy = ThompsonPolicy(session_seed(instance.instance_id, seed))
    proposed: list[str] = []  # every proposed mechanism (what the Probe follow-up lists)
    accepted: list[str] = []  # valid, non-duplicate mechanisms (the critic's memory)
    rounds: list[dict[str, Any]] = []
    verdicts: dict[str, dict[str, Any]] = {}
    trace: list[dict[str, Any]] = []
    for idx in range(1, calls + 1):
        frame, model = policy.choose()
        rec = client.complete(
            gen_specs[model],
            SYSTEM_THREAT_ANALYST,
            frame_prompt(instance, frame, proposed),
            temperature=temperature,
            max_tokens=8192,
            call_tag=f"{tag_prefix}:{instance.instance_id}:Adaptive:call{idx:02d}:{frame}:{model}",
            metadata={
                "instance": instance.instance_id,
                "geometry": "Adaptive",
                "round": idx,
                "frame": frame,
                "model": model,
            },
        )
        threats, ok = _parse_threat_list(rec.parsed_json, idx, frame)
        dicts = [t.model_dump() for t in threats]
        res = (
            judge.critic_round(
                instance, dicts, accepted, f"{tag_prefix}:{instance.instance_id}:Adaptive:r{idx}"
            )
            if dicts
            else []
        )
        reward = 0
        for threat, verdict in zip(dicts, res, strict=True):
            verdicts[str(threat["id"])] = verdict
            proposed.append(compact_mechanism(threat))
            if verdict["accepted"] and not verdict["duplicate"]:
                accepted.append(compact_mechanism(threat))
                reward += 1
        policy.update(frame, model, reward)
        trace.append({"call": idx, "frame": frame, "model": model, "reward": reward})
        rounds.append(
            {
                "round_idx": idx,
                "lens": frame,
                "model": model,
                "valid_json": rec.valid_json and ok,
                "threats": dicts,
                "prompt_tokens": rec.prompt_tokens,
                "completion_tokens": rec.completion_tokens,
                "cost_usd": rec.cost_usd,
                "raw_text": rec.raw_text,
            }
        )
    cell = {
        "instance_id": instance.instance_id,
        "model_role": "M1+M2",
        "model_id": "+".join(gen_specs[m].model_id for m in MODELS),
        "geometry": "Adaptive",
        "rounds": rounds,
        "policy": {
            "kind": "factorised_thompson",
            "prior": [PRIOR_SHAPE, PRIOR_RATE],
            "seed": seed,
            "trace": trace,
            "distinct_accepted": len(accepted),
        },
    }
    return cell, verdicts
