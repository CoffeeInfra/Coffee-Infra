"""The standard-BO path (changes 2-7).

Pins the pieces that make the infra loop a Bayesian optimizer rather than a
heuristic screen: the K-sample discriminative surrogate (mean + std), the EI
acquisition computed from the posterior, target-conditioned independent sampling,
Thompson batch selection, zero-shot warmstarting, and failure observations that
are recorded rather than censored. The legacy heuristic path stays covered by
test_infra_engine.py.
"""

from __future__ import annotations

import json

import pytest

from bayes.engine import ExecutionResult
from bayes.infra_engine import InfraEvolutionEngine, TransitionArchive
from bayes.infra_types import (
    Bottleneck,
    ExpectedTransition,
    FalsificationTest,
    ICLJudgment,
    InfraHypothesis,
    InfraOperation,
    MetricEstimate,
    RuntimeState,
    TransitionCase,
)
from bayes.llm_bo import (
    LLMSampler,
    LLMSurrogate,
    expected_improvement,
    serialize_history,
    target_score_from_history,
    thompson_pick,
)
from bayes.plans import Plan, PlanStore
from bayes.runtime_state import save_state
from bayes.trace_graph import build_graph, events_from_raw, save_graph
from simpleevolve.store import Paths


def _graph():
    rows = [
        {"trace_id": "t", "span_id": "run", "parent_id": None, "process_id": "p",
         "thread_id": "m", "component": "run", "layer": "run", "start_ns": 0,
         "end_ns": 1000, "clock_domain": "cpu", "dependency_ids": []},
        {"trace_id": "t", "span_id": "compute", "parent_id": "run", "process_id": "p",
         "thread_id": "m", "component": "compute", "layer": "compute", "start_ns": 0,
         "end_ns": 900, "clock_domain": "cpu", "dependency_ids": []},
    ]
    return build_graph(events_from_raw(rows))


def _state(state_id="base", speedup=1.0):
    return RuntimeState(
        state_id=state_id, commit_hash="c" * 40,
        objectives={"speedup": MetricEstimate(value=speedup, n=1)},
        bottlenecks=[Bottleneck(node_id="compute", component="compute",
                                resource="cpu", critical_share=0.9)],
        graph_ref="g0",
    )


def _hyp(i):
    return InfraHypothesis(
        schema_version=2, summary=f"h{i}", target_bottleneck="compute",
        preconditions={},
        operations=[InfraOperation(layer="kernel", component="compute", symbol=f"f{i}",
                                   action=f"accelerate_{i}", params={})],
        mechanism="m",
        expected_transition=ExpectedTransition(
            relieved_bottlenecks=["compute"], expected_new_bottlenecks=["softmax"]),
        invariants=["numerics unchanged"],
        falsification_tests=[FalsificationTest(metric="speedup", condition="decode")],
    )


# --- change 3: EI arithmetic -------------------------------------------------


def test_expected_improvement_above_best_is_the_gain():
    # mu well above best with tiny sigma: EI ~ mu - best.
    assert expected_improvement(1.10, 1e-4, 1.0) == pytest.approx(0.10, abs=1e-3)


def test_expected_improvement_rewards_uncertainty():
    # Below best, a wider posterior raises EI (a chance of beating the best).
    low = expected_improvement(0.98, 0.01, 1.0)
    high = expected_improvement(0.98, 0.20, 1.0)
    assert high > low > 0.0


def test_target_score_aims_beyond_best():
    assert target_score_from_history(1.2, 1.0, alpha=0.01) == pytest.approx(1.202)
    assert target_score_from_history(1.2, 1.0, alpha=0.0) == pytest.approx(1.2)


# --- change 2: K-sample surrogate --------------------------------------------


def test_surrogate_mean_and_std_from_k_samples():
    values = [1.0, 1.2, 1.1, 1.3, 1.0]
    calls = {"n": 0}

    def fake_run(prompt, *, cwd, model):
        v = values[calls["n"] % len(values)]
        calls["n"] += 1
        return json.dumps({"speedup": v})

    sur = LLMSurrogate(run_claude=fake_run, k_samples=5, sigma_floor=1e-6)
    out = sur.judge(_state(), [_hyp(0)], [])
    assert calls["n"] == 5, "one independent call per sample"
    j = out[0]
    assert len(j.posterior_samples) == 5
    assert j.posterior_mean == pytest.approx(sum(values) / 5)
    expected_std = (sum((v - sum(values) / 5) ** 2 for v in values) / 5) ** 0.5
    assert j.posterior_sigma == pytest.approx(expected_std)


def test_surrogate_sees_full_history_with_parent_and_failures():
    measured = TransitionCase(
        case_id="m", decision_timestamp="t", result_timestamp="t",
        parent_commit="p", candidate_commit="c", workload_split="throughput",
        pre_state_summary={"objectives": {"speedup": 1.0}},
        hypothesis=_hyp(0), code_diff_ref="", status="improved",
        outcome={"speedup": 1.1},
    )
    failed = TransitionCase(
        case_id="f", decision_timestamp="t", result_timestamp="t",
        parent_commit="p", candidate_commit=None, workload_split="throughput",
        pre_state_summary={"objectives": {"speedup": 1.0}},
        hypothesis=_hyp(1), code_diff_ref="", status="crashed",
        outcome={"speedup": 0.8, "failed": True},
    )
    lines = serialize_history([measured, failed])
    assert len(lines) == 2, "failures are not dropped"
    assert any("parent speedup=1" in ln for ln in lines)
    assert any("measured speedup=1.1" in ln for ln in lines)
    assert any("FAILED" in ln and "crashed" in ln for ln in lines)


# --- change 4: target-conditioned independent sampler ------------------------


def test_sampler_makes_one_call_per_candidate():
    calls = {"n": 0}

    def fake_run(prompt, *, cwd, model):
        calls["n"] += 1
        assert "TARGET absolute speedup" in prompt
        return json.dumps(_hyp(calls["n"]).to_dict())

    sampler = LLMSampler(run_claude=fake_run)
    out = sampler(_state(), [], 4, target_score=1.2)
    assert calls["n"] == 4, "independent draws, not one batched request"
    assert len(out) == 4


# --- change 5: Thompson batch selection --------------------------------------


def test_thompson_pick_uses_each_sample_slot():
    plans = [Plan(text=f"p{i}", stored_id=f"p{i}") for i in range(3)]
    # candidate 0 wins slot 0, candidate 2 wins slot 1.
    samples = {"p0": [1.5, 1.0], "p1": [1.4, 1.1], "p2": [1.3, 1.9]}
    picked = thompson_pick(plans, samples, 2)
    assert [p.id for p in picked] == ["p0", "p2"]


# --- engine integration: changes 3, 5, 6, 7 ----------------------------------


def _bo_judge(state, hyps, cases):
    out = []
    for i, h in enumerate(hyps):
        mean = 1.05 + 0.01 * (len(hyps) - i)
        out.append(ICLJudgment(
            expected_delta={"speedup": mean - 1.0}, elicited_intervals={},
            migration_scores={}, regression_risk_score=0.9, aleatoric_noise=0.0,
            prompt_sensitivity=0.0, novelty_penalty=0.0, evidence_coverage=1.0,
            pairwise_score=None, order_consistency=1.0,
            calibration_status="uncalibrated", abstain=False,
            posterior_mean=mean, posterior_sigma=0.02,
            posterior_samples=[mean - 0.02, mean, mean + 0.02],
        ))
    return out


@pytest.fixture
def bo_rig(tmp_path):
    paths = Paths(tmp_path)
    for d in (paths.traces, paths.runtime_states, paths.judgments, paths.shared):
        d.mkdir(parents=True, exist_ok=True)
    save_graph(paths.traces / "g0.json", _graph())
    save_state(paths.runtime_states / "base.json", _state())
    box = {"calls": 0}

    def implement_batch(plans):
        return [(plan, f"c{i:040d}") for i, plan in enumerate(plans)]

    def observe(plan, commit):
        box["calls"] += 1
        post = _state(state_id=f"post-{box['calls']}", speedup=1.2 + 0.01 * box["calls"])
        save_state(paths.runtime_states / f"{post.state_id}.json", post)
        return ExecutionResult(
            commit_hash=commit, score=post.objectives["speedup"].value, status="improved",
            metadata={"objectives": {"speedup": post.objectives["speedup"].value}},
            runtime_state_ref=post.state_id, trace_ref="g0",
            correctness_passed=True, require_runtime_metadata=True)

    engine = InfraEvolutionEngine(
        store=PlanStore(paths.shared / "plans"), paths=paths,
        archive=TransitionArchive(paths.transitions),
        generate_hypotheses=lambda state, cases, n: [_hyp(i) for i in range(n)],
        judge_hypotheses=_bo_judge,
        implement_batch=implement_batch, observe=observe,
        num_parents=1, n_children=6, top_k=2,
        acquisition="ei", selection="thompson",
        record_failures=True,
    )
    return engine, box, paths


def test_ei_acquisition_ignores_heuristic_terms(bo_rig):
    engine, _, _ = bo_rig
    engine._f_best = 1.0
    # Warm condition: EI engages only at/above bo_min_samples observations.
    engine._n_obs = engine.bo_min_samples
    j = _bo_judge(_state(), [_hyp(0)], [])[0]
    val = engine._acquisition(j, {}, _hyp(0).operations, "2026-01-01T00:00:00Z")
    assert val == pytest.approx(expected_improvement(j.posterior_mean, j.posterior_sigma, 1.0))
    # Risk and novelty differ, but EI must not move: they are not in the formula.
    from dataclasses import replace
    risky = replace(j, regression_risk_score=0.0, novelty_penalty=1.0)
    assert engine._acquisition(risky, {}, _hyp(0).operations, "2026-01-01T00:00:00Z") == val


def test_cold_start_degenerates_to_heuristic(bo_rig):
    # Below bo_min_samples observations the acquisition must NOT use EI even when
    # a posterior exists -- it falls back to the legacy heuristic (v3 behaviour),
    # then hands over to EI once enough observations accumulate.
    engine, _, _ = bo_rig
    engine._f_best = 1.0
    j = _bo_judge(_state(), [_hyp(0)], [])[0]
    ei = expected_improvement(j.posterior_mean, j.posterior_sigma, 1.0)
    engine._n_obs = engine.bo_min_samples - 1
    cold = engine._acquisition(j, {}, _hyp(0).operations, "2026-01-01T00:00:00Z")
    assert cold != pytest.approx(ei)
    engine._n_obs = engine.bo_min_samples
    warm = engine._acquisition(j, {}, _hyp(0).operations, "2026-01-01T00:00:00Z")
    assert warm == pytest.approx(ei)


def test_warmstart_measures_initial_points(bo_rig):
    engine, box, _ = bo_rig
    engine.warmstart_n = 3
    engine.run(generations=1, seed_text="baseline")
    ws = [p for p in engine.store.all() if p.generation == -2]
    assert len(ws) == 3, "three zero-shot initial points measured"
    assert all(p.result_ref for p in ws)
    # baseline(1) + warmstart(3) + generation top_k(2) = 6 real executions.
    assert box["calls"] == 6


def test_failures_are_recorded_not_censored(bo_rig):
    engine, box, paths = bo_rig

    def observe(plan, commit):
        box["calls"] += 1
        # The baseline measures fine; every candidate crashes.
        if (plan.metadata or {}).get("baseline") or plan.generation == -1:
            post = _state(state_id="base-post", speedup=1.0)
            save_state(paths.runtime_states / f"{post.state_id}.json", post)
            return ExecutionResult(
                commit_hash=commit, score=1.0, status="improved",
                metadata={"objectives": {"speedup": 1.0}},
                runtime_state_ref=post.state_id, trace_ref="g0",
                correctness_passed=True, require_runtime_metadata=True)
        return ExecutionResult(commit_hash=commit, score=None, status="crashed",
                               require_runtime_metadata=True)

    engine.observe = observe
    engine.run(generations=1, seed_text="baseline")
    executed = [p for p in engine.store.all() if p.generation >= 0 and p.commit_hash]
    assert executed
    for p in executed:
        assert p.true_score is not None, "a failure carries a defined score (change 7)"
        assert p.status == "crashed"
        assert not p.result_ref, "a failure is never a deployable state"
    # The failure score is below the baseline, so it can never be the incumbent.
    assert all(p.true_score < 1.0 for p in executed)
    # And the archive carries the failure outcome for the surrogate history.
    failed_cases = [c for c in engine.archive.all() if c.status == "crashed"]
    assert failed_cases
    assert all((c.outcome or {}).get("failed") for c in failed_cases)


def test_bo_calibration_records_absolute_scores(bo_rig):
    engine, _, _ = bo_rig
    engine.run(generations=1, seed_text="baseline")
    assert engine.calibration.records
    measured = [p for p in engine.store.all()
                if p.generation >= 0 and p.true_score is not None and p.result_ref]
    assert measured
    for p in measured:
        # BO mode stores an absolute prediction, not a delta.
        assert "predicted_score" in p.metadata
        assert p.metadata["predicted_score"] > 0.5