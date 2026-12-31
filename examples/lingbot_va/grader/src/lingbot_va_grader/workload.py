"""Scenario declaration and prompt drawing for the LingBot-VA workload.

A video-action request's cost is set by its *shape* — here the autoregressive
sequence length ``num_chunks`` (each chunk runs the video + action denoise loops
over the KV-cache transformer) — not by the prompt: the prompt changes what is
generated, never how long it takes. Resolution (128x128, two cameras) and the
denoise step counts (video 20, action 50) are fixed by the LIBERO config and
declared in ``static_facts``; the sequence length is the axis a per-shape win
must be diluted across. Prompts are drawn fresh per evaluation while the timing
comparison stays valid across draws.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Scenario:
    name: str
    num_chunks: int

    @classmethod
    def from_dict(cls, d: dict) -> "Scenario":
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown key(s) in scenario {d.get('name')!r}: {sorted(unknown)}")
        return cls(**d)

    def key(self) -> str:
        """Shape identity, for keying frozen reference data and timing caches."""
        return f"c{self.num_chunks}"

    def request(self, prompt: str, seed: int) -> dict:
        return {
            "prompt": prompt,
            "num_chunks": self.num_chunks,
            "seed": seed,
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
        """n (index, prompt) pairs. Indices are what the frozen reference is keyed on."""
        idx = [rng.randrange(len(self.prompts)) for _ in range(n)]
        return [(i, self.prompts[i]) for i in idx]
