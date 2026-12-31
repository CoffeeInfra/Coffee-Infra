"""Scenario declaration and prompt drawing for the FastWAM action-inference workload.

A FastWAM ``infer_action`` request's cost is set by its *shape* — the action
chunk length ``action_horizon`` (number of action tokens denoised against the
frozen video KV cache) — not by the prompt or image content: those change what
is predicted, never how long it takes. The image is a fixed synthetic
observation (seeded), the denoise step count is fixed at 10, and the prompt is
drawn fresh per evaluation while the timing comparison stays valid across draws.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Scenario:
    name: str
    action_horizon: int
    num_inference_steps: int = 10

    @classmethod
    def from_dict(cls, d: dict) -> "Scenario":
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown key(s) in scenario {d.get('name')!r}: {sorted(unknown)}")
        return cls(**d)

    def key(self) -> str:
        return f"h{self.action_horizon}|s{self.num_inference_steps}"

    def request(self, prompt: str, seed: int) -> dict:
        return {
            "prompt": prompt,
            "action_horizon": self.action_horizon,
            "num_inference_steps": self.num_inference_steps,
            "seed": seed,
            "image_seed": 1234,
        }


@dataclass
class PromptPool:
    prompts: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path) -> "PromptPool":
        data = json.loads(Path(path).read_text())
        prompts = data["prompts"] if isinstance(data, dict) else data
        if not prompts:
            raise ValueError(f"empty prompt pool at {path}")
        return cls(prompts=list(prompts))

    def draw(self, rng: random.Random, n: int) -> list[tuple[int, str]]:
        idx = [rng.randrange(len(self.prompts)) for _ in range(n)]
        return [(i, self.prompts[i]) for i in idx]
