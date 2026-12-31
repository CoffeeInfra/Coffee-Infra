# v4: standard Bayesian optimization

v4 is v3's code + examples (trajectories/results removed), with the infra loop
changed from a heuristic evolutionary screen into a standard Bayesian optimizer,
using an in-context LLM surrogate.

## The loop now

Each generation repeats the standard BO steps:

1. History: every measured candidate, with its parent's score and its absolute
   measured speedup. Failures are included with a defined low score.
2. Surrogate: for each candidate, K independent LLM predictions of its absolute
   speedup over the full history. Mean = predicted score, std = uncertainty.
3. Acquisition: expected improvement (EI) from (mean, std) and the best observed
   score. No hand-weighted formula.
4. Selection: Thompson sampling over the K predictions (batch), or argmax EI.
5. Measure the selected candidates, append the results, repeat.

The four infra gates (applicability / headroom / coupling / robustness) are kept
as feasibility constraints: candidates are filtered first, then ranked by EI.

## What changed, by file

| change | what | where |
|---|---|---|
| 2 | K-sample discriminative surrogate (mean + std, absolute score, full history, bias correction) | `bayes/llm_bo.py: LLMSurrogate`; posterior fields on `ICLJudgment` (`bayes/infra_types.py`) |
| 3 | EI acquisition replacing the heuristic formula | `bayes/infra_engine.py: _acquisition` (ei branch) |
| 4 | target-conditioned independent candidate sampling | `bayes/llm_bo.py: LLMSampler`; `speccomp/driver.py: _ask_bo` |
| 5 | Thompson-sampling batch selection | `bayes/llm_bo.py: thompson_pick`; `bayes/infra_engine.py: _select` |
| 6 | zero-shot warmstart (measure n initial points) | `bayes/infra_engine.py: warmstart`; `speccomp/driver.py` run loop |
| 7 | failures recorded with a defined low score, not censored | `bayes/infra_engine.py: _failure_score`, iterate, `_save_case` |

Change 1 (fixed parent per round) needed no code change: the parent is already
fixed within a generation, so round = generation. History serialization carries
the parent's score so cross-generation observations stay interpretable.

## Config switches (ablation)

v4 defaults to the BO path. To reproduce the old heuristic behavior, set in
`task.yaml`:

```yaml
judge:
  kind: icl          # instead of llm_bo
infra:
  acquisition: heuristic   # instead of ei
  selection: argmax        # instead of thompson
spec:
  warmstart_n: 0           # instead of 5
  record_failures: false   # instead of true
```

BO knobs: `judge.k_samples` (K, default 10), `judge.sigma_floor`,
`infra.xi` (EI margin), `spec.sampler_target_alpha` (default 0.01),
`spec.failure_penalty` (default 0.1).

## Tests

- `tests/test_llm_bo.py`: 11 new tests covering changes 2-7. All pass.
- The legacy heuristic path is unchanged: all previously passing tests still pass.
- The 24 failed / 38 errored tests are pre-existing environment issues (missing
  example task files / git repos); the failure set is identical to v3.

Run the BO tests:

```bash
env -u VIRTUAL_ENV -u PYTHONPATH uv run pytest tests/test_llm_bo.py -v
```
