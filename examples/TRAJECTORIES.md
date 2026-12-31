# Evolution trajectories — durable copies

`/opt`, `/root` and `/tmp` are **wiped on a container restart** on this box; only
`/mnt/workspace` survives. The live run dirs are on local disk for speed, so the
trajectories are copied here.

| trajectory | model | generations | status |
|---|---|---|---|
| [`h3_sol/results/round1-qwen4max`](h3_sol/results/round1-qwen4max) | `qwen4-max[1m]` | 12 of 20 | stopped by the framework's plateau rule |
| [`h3_sol2/results/round2-glm53`](h3_sol2/results/round2-glm53) | `gateway/glm-5.3` | 20 planned | **live** — this copy is a snapshot, re-sync to refresh |
| [`h3_sol2/results/aborted-effort-xhigh`](h3_sol2/results/aborted-effort-xhigh) | glm-5.3 | 4 barren | aborted: GLM rejects `--effort xhigh` |
| [`h3_sol2/results/aborted-precondition`](h3_sol2/results/aborted-precondition) | glm-5.3 | 2 barren | aborted: `steps: [4]` precondition bug |

The two aborted runs are kept because their failure records are the evidence for
two fixes now documented in `h3_sol2/task.yaml`.

## What is in a trajectory

```
repo/                     git repo with EVERY candidate commit  <- the codebase
shared/attempts/          score, per-shape feedback, quality verdict, overlay list
shared/bayes_plans/       hypotheses, judgments, screening reasons
shared/transitions/       lineage edges: parent -> candidate, with objectives
shared/judgments/         bayes calibration snapshots
shared/evolve_memory.md   the run's own accumulated notes
shared/target_profile.json  measured device constants (GB200, HBM 6690 GB/s, ...)
shared/eval_logs/*/*.log  worker stderr: timings, engine logs, wedges
config.yaml               the frozen declaration this run actually used
call_log.csv              one row per claude call: kind, duration, status
progress.csv              per-generation best / evals / wall time
brood_plan.log            the strategy mix chosen each generation
```

**Deliberately not copied** (rebuildable, and 99.9% of the bytes):
`eval_logs/*/cand_tensors/` (93 GB / 41 GB of dumped activations),
`private/grader_venv/` (rebuilt in ~1 min), `agents/` worktrees (every commit is
already in `repo/`).

## Extracting a champion's infra codebase

Every candidate — not just the winner — is a commit in `repo/`, so any point in
the lineage reconstructs exactly.

```bash
cd /mnt/workspace/user/iterate/v3/examples

# the lineage, best first
python3 extract_champion.py h3_sol/results/round1-qwen4max --list

# the winner's overlay + a CHAMPION.json with score, feedback, quality verdict
python3 extract_champion.py h3_sol/results/round1-qwen4max --best --out /tmp/champ

# any specific commit
python3 extract_champion.py h3_sol2/results/round2-glm53 --commit 395efa53 --out /tmp/c

# a RUNNABLE seed: an existing seed tree with the champion overlay installed
python3 extract_champion.py h3_sol/results/round1-qwen4max --best \
    --seed h3_sol2/seed --out /tmp/newseed
```

The overlay is a set of files that shadow `vllm_omni.*` / `vllm.*` at import time
through the `h3spec` finder. To run one, place it inside a seed tree and point the
engine at that tree — `--seed` does exactly that. This is how round 2 was seeded
from round 1's champion.

`_root_*` / `_orig_*` mirror directories are stripped by default (dead code the
round-1 agents left behind, counted in the fingerprint but never imported).
`--keep-mirrors` reproduces the tree byte-for-byte.

## Re-syncing the live round-2 run

```bash
bash /opt/h3sol/setup/preserve_runs.sh
```

Idempotent; safe to run while the driver is live (it only reads the source). If
`/opt` has already been wiped, the script is also kept at
`/mnt/workspace/user/h3-env-setup/preserve_runs.sh`.

## Reading the results honestly

**Compare absolute candidate times, not speedup ratios.** Reference and candidate
cannot be co-resident on this device, so each runs as a whole block with a model
load between them, and nothing cancels the between-block difference. Measured
across the four champions:

| commit | round/gen | candidate | stock reference | ratio |
|---|---|---|---|---|
| `517dcbe0` | 1 / gen7 | 15.75 s | 24.69 s | 1.568 |
| `561b33cd` | 2 / gen0 | 15.70 s | 25.07 s | 1.597 |
| `4a95ab9a` | 2 / gen3 | 15.65 s | 25.02 s | 1.598 |
| `395efa53` | 2 / gen5 | 15.69 s | 25.37 s | 1.616 |

Candidate spread **0.64%**, reference spread **2.75%**. The ratio climbing from
1.568 to 1.616 is almost entirely the reference block getting slower. Within-block
MAD is 0.2%, which does **not** bound this — only more block pairs would.

Round 1's headline win is real (24.7 s → 15.75 s, 36%, far outside that noise).
The small late-generation increments, in both rounds, are not established.
