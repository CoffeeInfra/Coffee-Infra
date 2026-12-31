"""Standard Bayesian optimization components (in-context LLM surrogate).

These pieces turn the infra loop into a standard Bayesian optimizer instead of a
heuristic evolutionary screen:

- a discriminative LLM surrogate that predicts an ABSOLUTE score for a candidate
  from the full observation history, using K independent samples per candidate;
  the empirical mean is the prediction, the empirical std is the uncertainty;
- the expected-improvement (EI) acquisition computed from (mean, std);
- a target-conditioned candidate sampler (independent draws, performance-first
  history);
- Thompson-sampling batch selection over the K surrogate samples;
- helpers for zero-shot warmstarting.

Every LLM call goes through an injected ``run_claude`` callable, so the arithmetic
is unit-testable with a fake, exactly like the rest of ``bayes``.

Units: everything here is in "higher is better" space. ``minimize`` tasks negate
scores on the way in (the engine handles orientation), so EI never flips sign.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

from simpleevolve.types import MEASURED_STATUSES


# --- acquisition -------------------------------------------------------------


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _norm_pdf(z: float) -> float:
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def expected_improvement(mu, sigma, best, xi: float = 0.0,
                         sigma_floor: float = 1e-6) -> float:
    """Expected improvement for MAXIMIZATION.

    ``mu``/``sigma`` are the surrogate's predicted score and uncertainty;
    ``best`` is the best score observed so far. EI is the expected amount by
    which the candidate beats ``best`` (zero when it does not). A larger
    ``sigma`` raises EI: an uncertain candidate might beat the prediction.
    ``xi`` is an optional exploitation margin subtracted from the improvement.
    """
    mu, sigma, best = float(mu), float(sigma), float(best)
    sigma = max(sigma, sigma_floor)
    z = (mu - best - xi) / sigma
    return sigma * (z * _norm_cdf(z) + _norm_pdf(z))


# --- history serialization ---------------------------------------------------


def _parent_score(case, score_key: str):
    pre = (case.pre_state_summary or {}).get("objectives") or {}
    v = pre.get(score_key)
    return float(v) if isinstance(v, (int, float)) else None


def _outcome_score(case, score_key: str):
    out = case.outcome or {}
    v = out.get(score_key)
    return float(v) if isinstance(v, (int, float)) else None


def serialize_history(cases, score_key: str = "speedup",
                      performance_first: bool = False) -> list[str]:
    """One line per observation, carrying the parent context and the ABSOLUTE
    measured speedup. Failures are included with their defined low score (or a
    FAILED marker), never dropped — a surrogate that only sees successes is
    systematically optimistic.

    ``performance_first`` puts the measured score before the description, the
    order the candidate sampler uses.
    """
    lines = []
    for c in cases:
        h = c.hypothesis
        ops = "; ".join(f"{o.layer}.{o.component}:{o.action}" for o in h.operations)
        parent = _parent_score(c, score_key)
        parent_txt = (f"parent {score_key}={parent:.4g}"
                      if parent is not None else "parent unknown")
        val = _outcome_score(c, score_key)
        measured = c.status in MEASURED_STATUSES
        if measured and val is not None:
            perf = f"measured {score_key}={val:.4g}"
        elif val is not None:
            perf = f"FAILED ({c.status}), {score_key}={val:.4g}"
        else:
            perf = f"FAILED ({c.status})"
        strat = f"[{h.strategy}] " if h.strategy else ""
        desc = f"{strat}{h.summary} (target={h.target_bottleneck}; {ops})"
        if performance_first:
            lines.append(f"{perf} | {parent_txt} | {desc}")
        else:
            lines.append(f"{desc} | {parent_txt} | {perf}")
    return lines


def state_absolute_score(state, score_key: str = "speedup") -> float | None:
    for k in (score_key, "priced_speedup", "score"):
        m = (state.objectives or {}).get(k)
        if m is not None:
            return float(m.value)
    return None


# --- discriminative LLM surrogate --------------------------------------------

_SURROGATE_SCHEMA = (
    '{"speedup": <predicted ABSOLUTE speedup relative to the ORIGINAL baseline: '
    '1.0 means no change, 1.05 means 5% faster, 0.98 means 2% slower. Output a '
    'single number, not a change-from-parent and not a percentage string.>}'
)


class LLMSurrogate:
    """p(s | h, D_n) via in-context regression, K independent samples.

    For each candidate: serialize the FULL history, append the candidate, ask the
    model for its absolute speedup. Repeat K times, shuffling the history order
    each time (the model is order-sensitive). The mean of the K predictions is
    the predicted score; their standard deviation is the uncertainty. An optional
    prequential calibrator corrects the mean by the bias its past predictions
    earned — applied here, once, so the acquisition does not correct it again.
    """

    def __init__(self, *, run_claude, model: str = "sonnet", k_samples: int = 10,
                 sigma_floor: float = 1e-3, calibration=None, cwd: Path | None = None,
                 context_text: str = "", seed: int = 0, parallel: bool = False,
                 score_key: str = "speedup", minimize: bool = False):
        self._run = run_claude
        self.model = model
        self.k_samples = max(1, int(k_samples))
        self.sigma_floor = sigma_floor
        self.calibration = calibration
        self.cwd = Path(cwd) if cwd else Path(".")
        self.context_text = context_text
        self.seed = seed
        self.parallel = parallel
        self.score_key = score_key
        self.minimize = minimize
        self._frozen_at = ""

    def _prompt(self, hyp, history_lines: list[str]) -> str:
        from .adapters import hypothesis_to_text

        hist = "\n".join(history_lines) or "(no observations yet)"
        measured = (f"WHAT HAS BEEN MEASURED about the engine (estimate every gain "
                    f"against this; an intervention cannot save more time than its "
                    f"target takes):\n{self.context_text.strip()}\n\n"
                    if self.context_text else "")
        return (
            measured +
            "You are the surrogate model in a Bayesian optimizer. Below are past "
            "interventions and their MEASURED absolute speedups (relative to the "
            "original baseline). Predict the absolute speedup the NEW candidate will "
            "achieve when applied to the current parent.\n\n"
            f"OBSERVATIONS (history):\n{hist}\n\n"
            f"NEW CANDIDATE:\n{hypothesis_to_text(hyp)}\n\n"
            f"Answer as one JSON object only, this schema:\n{_SURROGATE_SCHEMA}\n"
            "Ground the prediction in the observations. If the candidate is unlike "
            "anything observed, predict near the parent's speedup rather than "
            "inventing a large gain."
        )

    def _one(self, prompt: str) -> float:
        from .adapters import _extract_json

        out = self._run(prompt, cwd=self.cwd, model=self.model)
        data = _extract_json(out)
        if isinstance(data, dict):
            for key in ("speedup", "score", "overall_speedup", "predicted_speedup"):
                v = data.get(key)
                if isinstance(v, (int, float)):
                    return float(v)
        raise ValueError("no numeric speedup prediction in model output")

    def _orient(self, x: float) -> float:
        return -x if self.minimize else x

    def _samples_for(self, hyp, history_lines: list[str], rng: random.Random) -> list[float]:
        preds = []
        for _ in range(self.k_samples):
            shuffled = history_lines[:]
            rng.shuffle(shuffled)
            try:
                preds.append(self._one(self._prompt(hyp, shuffled)))
            except Exception:
                continue
        return preds

    def judge(self, state, hypotheses, cases) -> list:
        from .calibration import utcnow
        from .infra_types import ICLJudgment

        self._frozen_at = utcnow()
        history = serialize_history(cases, self.score_key)
        rng = random.Random(self.seed)
        parent = state_absolute_score(state, self.score_key)
        parent_o = self._orient(parent) if parent is not None else 0.0

        if self.parallel and self._run is not None and len(hypotheses) > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=min(len(hypotheses), 16)) as pool:
                sample_lists = list(pool.map(
                    lambda h: self._samples_for(h, history, random.Random(self.seed)),
                    hypotheses))
        else:
            sample_lists = [self._samples_for(h, history, rng) for h in hypotheses]

        out = []
        for hyp, preds in zip(hypotheses, sample_lists, strict=True):
            if preds:
                oriented = [self._orient(p) for p in preds]
                mu = sum(oriented) / len(oriented)
                var = sum((p - mu) ** 2 for p in oriented) / len(oriented)
                sigma = max(math.sqrt(var), self.sigma_floor)
            else:
                mu = parent_o
                sigma = self.sigma_floor
                oriented = []
            status = "uncalibrated"
            if self.calibration is not None:
                mu = self.calibration.correct_center(self._frozen_at, mu)
                status = self.calibration.status(self._frozen_at)
            out.append(ICLJudgment(
                expected_delta={"speedup": mu - parent_o},
                elicited_intervals={}, migration_scores={},
                regression_risk_score=0.0, aleatoric_noise=0.0,
                prompt_sensitivity=0.0, novelty_penalty=0.0,
                evidence_coverage=1.0, pairwise_score=None,
                order_consistency=1.0, calibration_status=status, abstain=False,
                posterior_mean=mu, posterior_sigma=sigma,
                posterior_samples=oriented,
            ))
        return out


# --- target-conditioned candidate sampler ------------------------------------


class LLMSampler:
    """p(h | s', D_n): independent draws conditioned on a target score.

    Each draw is ONE LLM call (a single call asked for N candidates returns N
    correlated near-duplicates). The history is shown performance-first, ending
    with the target score and a blank candidate. An optional
    per-draw strategy hint preserves brood diversity.
    """

    def __init__(self, *, run_claude, model: str = "sonnet", cwd: Path | None = None,
                 seed: int = 0, score_key: str = "speedup"):
        self._run = run_claude
        self.model = model
        self.cwd = Path(cwd) if cwd else Path(".")
        self.seed = seed
        self.score_key = score_key

    def _prompt(self, history_lines: list[str], target_score: float,
                strategy_hint: str = "") -> str:
        from .adapters import _HYPOTHESIS_SCHEMA

        hist = "\n".join(history_lines) or "(no observations yet)"
        hint = (f"Strategy direction for this draw: {strategy_hint}\n\n"
                if strategy_hint else "")
        return (
            "You are the candidate sampler in a Bayesian optimizer. Below are past "
            "interventions with their MEASURED absolute speedups. Propose ONE NEW "
            "intervention that you expect to achieve an absolute speedup of at least "
            f"{target_score:.4g} (relative to the original baseline).\n\n"
            f"OBSERVATIONS (measured speedup first):\n{hist}\n\n"
            f"TARGET absolute speedup: {target_score:.4g}\n\n"
            + hint +
            "Output exactly ONE hypothesis as a single JSON object following this "
            f"schema:\n{_HYPOTHESIS_SCHEMA}\n\n"
            "Name a target bottleneck, concrete cross-layer operations, the code_refs "
            "it changes, the mechanism, the expected bottleneck migration, and at "
            "least one falsification test. Do not re-propose a mechanism the history "
            "already ruled out. Aim beyond the best observed score, not at a boundary "
            "or rounded value."
        )

    def __call__(self, state, cases, n: int, *, target_score: float,
                 context_block: str = "", strategies=None) -> list:
        from .adapters import parse_hypotheses

        history = serialize_history(cases, self.score_key, performance_first=True)
        rng = random.Random(self.seed)
        out = []
        for i in range(n):
            hint = ""
            if strategies:
                hint = strategies[i % len(strategies)]
            shuffled = history[:]
            rng.shuffle(shuffled)
            prompt = self._prompt(shuffled, target_score, hint)
            if context_block:
                prompt = context_block + "\n\n" + prompt
            try:
                raw = self._run(prompt, cwd=self.cwd, model=self.model)
                valid, _errors = parse_hypotheses(raw)
                if valid:
                    out.append(valid[0])
            except Exception:
                continue
        return out


def target_score_from_history(best: float, worst: float, alpha: float = 0.01) -> float:
    """The target score, mirrored for maximization.

    s' = best + alpha * (best - worst). alpha > 0 aims beyond the best observation;
    alpha = 0 aims at the best; -1 <= alpha < 0 aims inside the observed range.
    """
    return float(best) + float(alpha) * (float(best) - float(worst))


# --- Thompson-sampling batch selection ---------------------------------------


def thompson_pick(plans, samples_by_id: dict, k: int, rng: random.Random | None = None):
    """Batch Thompson sampling over the K surrogate samples.

    Slot j takes each candidate's j-th posterior sample (a draw from the
    approximate posterior) and picks the argmax, without replacement. This is a
    standard batch-BO rule and needs no extra LLM calls: the samples already
    exist from the surrogate. Candidates with no samples sort last.
    """
    remaining = list(plans)
    chosen = []
    for j in range(k):
        if not remaining:
            break

        def draw(p):
            s = samples_by_id.get(p.id) or []
            return s[j % len(s)] if s else float("-inf")

        best = max(remaining, key=draw)
        chosen.append(best)
        remaining.remove(best)
    return chosen
