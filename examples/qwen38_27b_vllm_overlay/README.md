# vLLM + Qwen3.8-27B (BF16 dense hybrid) — same predictions, faster engine

Specialise **vLLM itself** for one fixed target: `Qwen/Qwen3.8-27B` on a single
GB200, one engine, one request-set. The engine under optimisation is the
installed vLLM 0.32.0 in `/mnt/workspace/user/venvs/vllm032` (which
supports the `Qwen3_5ForConditionalGeneration` architecture natively); the
harness owns the engine configuration, the workload, the prompts and the
reference answers, and none of those are in the checkout.

The model is a 27B dense hybrid: 64 layers, hidden 5120 — 48 gated-DeltaNet
linear-attention layers (16 key / 48 value heads, head_dim 128, conv kernel 4)
and 16 full-attention layers (24q/4kv, head_dim 256, partial RoPE), a dense FFN
(no MoE anywhere), MTP speculative decoding, a Qwen3.5 vision tower, and a
262 144-token context. The checkpoint is ~52 GiB of unquantised BF16. Only 16 of
the 64 layers keep KV (64 KiB/token), but the GDN recurrent state is live in
every layer, so long prompts stress both the chunked scan and the KV append.

The delivered artifact is **what the engine predicts**. A candidate must keep
emitting stock's answers — on every scored request and every off-spec request —
and be faster. Stock's *free-running decode stream* is not bit-reproducible on
this architecture (it parts at near-ties), but its **teacher-forced argmax is**
(the build froze `screen_argmax` = 1.0 on all 84 pool entries × 3 repeats, with
0.0000 nats self-drift). So equivalence is measured on the forced column, and
"stock's answers" is four enforced checks and one report:

1. **exact output length** — under `ignore_eos` every row is exactly as long as
   requested; with EOS honoured, an early stop must be an EOS. Checked on every
   timed repetition. (A shorter answer is a faster answer; nothing else catches
   truncation.)
2. **teacher-forced token agreement, position by position** (`teacher_argmax_exact`)
   — stock's continuation is put back after the *whole* prompt, at its real length
   (up to 240k tokens), and at every forced position the candidate's argmax is
   compared with stock's. The **count** of positions that chose a different token
   is held, per row, to `min(max(8, 0.01·n), 0.02·n)`: **164 of 16384, 82 of 8192,
   5 of 256, 0 of 8**. Fail-closed if the column is missing. Worst row counts.
   The exact flip count and the first positions are reported whether or not the
   row passes, so a passing candidate still shows how close it was.
   Long context **and** long output are both covered: `ctx240_gen16k` forces
   16384 positions 240000 tokens deep (256384 total, against the model's 262144
   limit), `ctx128_gen8k` 8192 at 128000, `gen_16k` 16384 at 8192.

   **Why a threshold and not zero** (changed 2026-12-10 after measuring it):
   argmax is a discontinuous function of the logits. A candidate that rerouted
   the 16 full-attention layers' chunked prefill drifted **0.00035 nats mean,
   0.0144 worst row** — inside the 0.02 drift budget, so check 3 passed it — yet
   flipped **56 of 207736** forced positions (0.027%), all in the long-context
   shapes. Zero tolerance refuses *every* reduction-order change, which closes
   the largest non-GEMM axis on this target (attention is 18.9% of device time at
   240k). The scores are the sensitive quantity; checks 3 and 4 still hold them.

   **The three numbers:** floor 8 because a pure share is harsh on short columns
   (the highest measured flip *rate* was 3/256 = 1.17% on `ctx_240k`, while the
   16384-position columns ran 0.06–0.12%); frac 1% for long columns; cap 2% so the
   floor cannot open a hole on a very short one (`off_mixed` forces 8 positions,
   where a floor of 8 would admit 100% — below n=400 the cap binds).

   **Not a licence to approximate.** The 855 exact-tie positions (0.2058%) are
   **not** exempt; they count against the allowance like any other. A decode path
   emitting the runner-up every 16th step flips 6.25% = 1024 of 16384 and is
   rejected by 6.25x. Stock itself flips **zero** (`screen_argmax` = 1.0 on all
   84 entries × 3 repeats), so this allowance is an author-granted tolerance, not
   a noise calibration.
3. **the column's scores (prefill path, full context)** — conjunctive with check
   2, because identical argmax does not imply identical scores: a candidate can
   rank every token the same and still move the distribution. At each forced
   position the engine's logprob for stock's token must be within **0.02 nats
   mean absolute drift** of stock's, with at most **2% of positions** moving
   more than **2 nats** (per row; worst row counts). Both are floors: the
   effective allowance is `max(floor, 3 × what stock moved against its own
   repeat)` on that row / at that position. Full length matters: the multi-chunk
   prefill and the GDN state carried between chunks only exist past one
   16384-token chunk.
4. **decode self-consistency** — the candidate's own timed output is scored by
   the candidate's own prefill path (held to stock by checks 2–3). Greedy decoding
   emits the argmax, so the *regret* `top1_logp − logp(emitted)` is held, as
   a mean and as the share of positions with regret above 1 nat: **pooled
   over every row drawn for a scenario**, to `max(floor, 1.5 × stock's worst
   pooled pool entry)` — the tight check — and **per row** to
   `max(floor, 4 × stock's worst single row)` — a gross-error check (floors
   0.02 nats / 1%). Pooling matters: a single row's share is coarse and
   stock's worst single row is noisy. This is the check that sees decode
   kernels, the KV append, CUDA-graph decode and MTP draft/verify.
   `make_refdata.py --recalibrate` re-measures only this calibration in place.
5. **the timed stream against stock's stream** — reported, not gated: the decode
   stream is not the reproducible part of this architecture. This is exactly why
   check 2 is measured under teacher forcing rather than on the stream: stock
   fails a stream-identity gate against itself, and passes a forced-argmax one.

## This is a port — what is proven and what is not

This example is ported from `qwen38_flash_vllm` (the NVFP4 hybrid case that ran
50 generations to a 1.106× champion). The harness, the gate, the overlay and
kernel machinery (`q38spec`), the seed tooling (`bench.py`, `opbench.py`,
`devprofile.py`) and the calibration workflow are carried over as-is; they are
model-agnostic in their executable code. What does **not** carry over is any
measurement taken on the old checkpoint:

| carried over (design) | re-measured here (measured 2026-11-15) |
|---|---|
| the three-check gate and all budget floors (`grader.args`) | the per-row drift calibration, the regret calibration — `make_refdata.py` |
| `ref_timing: per_eval` (stock re-timed every evaluation) | whether stock timing drifts as hard on this host with this checkpoint — `probe_determinism.py` |
| FULL_DECODE_ONLY cudagraph mode as the known-safe default | whether FULL_AND_PIECEWISE is correct on this checkpoint (the old one graph-captured short prefill chunks wrongly — unprobed here) |
| the shape set and the off-spec block | per-shape stock times, the per-kernel profile — both measured 2026-11-15 (`make_refdata.py`, `seed/devprofile.py`); the `measured_profile` block in task.yaml holds the numbers |
| refusal of `VLLM_BATCH_INVARIANT` for the GDN layers (same vLLM build) | the actual wobble stock shows against itself — measured: zero drift on every screened row, and `probe_determinism.py` passes with the floors unchanged |

**Validation status (2026-11-16):** engine smoke, `make_refdata.py
--rebuild-passages`, `probe_determinism.py --tag stock3` and
`seed/devprofile.py --no-overlay` have all run on this checkpoint over the
widened scored set — all sixteen scenarios frozen with zero self-drift and
full witness coverage, and the probe reproducible across 3 calls. The
reference data, calibrations, `measured_profile` and the baseline numbers
below are from that freeze. The task is ready for evolution.

## The workload

| scenario | batch | prompt | generate | what it stresses |
|---|---|---|---|---|
| `chat_1k` | 1 | 1 024 | 1 024 | decode, short context, MTP accept/verify |
| `prefill_4k` | 1 | 4 096 | 64 | small prefill + step overhead |
| `ctx_32k` | 1 | 32 768 | 3 000 | long document + long answer |
| `ctx_128k` | 1 | 128 000 | 512 | 8 prefill chunks, prose |
| `ctx_240k` | 1 | 240 000 | 256 | 15 chunks, near the 262 144 position limit |
| `gen_16k` | 1 | 8 192 | 16 384 | reasoning-length generation |
| `ctx128_gen8k` | 1 | 128 000 | 8 192 | long context **and** long generation together |
| `ctx240_gen16k` | 1 | 240 000 | 16 384 | **both axes at the limit**: a 16 384-position forced column 240 000 tokens deep (256 384 of the 262 144 limit), 16 prefill chunks then 16 384 decode steps against that state |
| `batch8_2k` | 8 | 2 048 | 1 024 | one 16 384-token prefill step, then 8-wide decode |
| `batch4_32k` | 4 | 32 768 | 3 072 | 8 full chunks prefilled together, 4-wide decode deep in context |
| `mm_1024` | 1 | 4 096 + 1×1024px | 256 | vision tower, merged 5k-position sequence |

Off-spec, held to the same gate and timed: `off_batch4` (4 × 2k → 128),
`off_ctx77k` (77 777 → 128, an undeclared length), `off_short` (37 → 512),
`off_eos` (2 × 1k → ≤512, EOS honoured), `off_mixed` (4 × 4k → 8/64/256/1024),
`off_batch_mixed_ctx` (one 4-row batch at 2k/8k/7 777/40 960 → 128 each —
mixed context lengths inside a single batch).

## Layout

```
seed/                     the run's starting repo (the agent works here)
seed/q38spec/             the overlay package: install() + overlay/ + kernels/
seed/q38spec/overlay/     shadowed vllm.* modules (the Python half of the patch)
seed/q38spec/kernels/     candidate CUDA sources, nvcc build, ctypes loader
seed/bench.py             agent-facing local harness (same checks as the grader + timing vs stock timed here)
seed/opbench.py           op-level capture/replay A/B (minutes, no engine)
seed/devprofile.py        nsys profile per shape / kernel, stock or overlay
profile/                  the stock profile tool this task description is written from
seed/refdata/             GENERATED by make_refdata.py (public prompts, public corpus)
grader/                   worker protocol -> length/column/self-consistency gate -> score
taskdata/                 GENERATED by make_refdata.py; private to the grader
taskdata_smoke/           GENERATED for task_smoke.yaml; private too
task.yaml                 the real task
task_smoke.yaml           wiring test on Qwen2.5-0.5B (minutes)
make_refdata.py           freezes stock answers, calibrations and timings
merge_refdata.py          merge ONE newly-built shape into a frozen reference (see below)
task_addshape.yaml        isolated build dirs for adding a shape without touching taskdata
probe_determinism.py      does config X reproduce itself inside the budget? one load
ENV.md                    engine spec card: pinned versions, hardware gates, staging
engine-requirements.lock.txt  the qualified 198-package engine venv
run_50g.sh                the 50-generation launch (5 plans -> top-2, no early stop)
supervise_50g.sh          restart-on-crash wrapper around run_50g.sh
cache_snapshot.sh         save/restore the instance-local JIT caches (see ENV.md 5)
```

### The kernel surface

The hot source-level kernels for this model live in the venv as
Python (Triton / CuTe-DSL) and are changed by overlaying the file:

* `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` — the GDN
  layer composition (48 of 64 layers)
* `vllm/model_executor/layers/mamba/ops/` — `causal_conv1d.py`,
  `layernorm_gated.py`, `mamba_ssm.py` (decode), the `ssd_*` chunked scan
  (prefill), `gdn_chunk_cutedsl/`
* `vllm/model_executor/models/qwen3_5.py` — layer wiring, MTP, the vision
  tower's merge into the sequence

The two largest single ops are binaries — the BF16 GEMMs (cuBLASLt nvjet,
skinny M=1..8 decode shapes and the split-K prefill shapes) and the
FlashInfer/FA attention kernels — whose call sites are Python, so an overlay
can route the shapes it covers to a kernel from this directory.

vLLM's own compiled extensions cannot be rebuilt on this host, but candidate
device code can be. `q38spec/kernels/src/*.cu` (CUDA) and `*.cpp` (host C++)
are compiled by the seed's own driver with the host nvcc (CUDA 13.0, `sm_100a`,
CUTLASS/CuTe headers on the include path, extra flags from `src/BUILD_FLAGS`)
into a small C-ABI shared library, cached by source hash under
`q38spec/kernels/build/` (git-ignored), and loaded through ctypes from an
overlaid Python module:

```python
from q38spec import kernels
lib = kernels.try_load()          # None when this host cannot build
```

It uses `nvcc -shared -Xcompiler -fPIC -O3 -arch sm_100a` directly, **not**
`torch.utils.cpp_extension`: on this one-core host the torch helper spends
minutes preprocessing headers before it reaches the candidate's file, while
the direct build takes about a second. The loader takes the current torch
stream and never synchronises, so kernels are safe inside the
`FULL_DECODE_ONLY` CUDA graphs. The shipped `q38_add_rmsnorm_bf16` is a
working template; `q38spec/kernels/README.md` documents the ABI, a worked
`fused_add_rmsnorm` replacement, and the precision/fallback rules. Both
`q38spec/overlay/` and `q38spec/kernels/` are declared in `spec.engine_paths`,
so both count as engine changes.

## Why this case is shaped the way it is

* **Reference and candidate cannot be co-resident** (~52 GiB of weights, and
  one engine at `gpu_memory_utilization` 0.78 claims ~140 GiB of the 180 GiB
  device), so each role loads alone and runs its whole block.
* **Stock is not expected to be token-reproducible.** Two identical calls in
  one process part wherever the engine was near a tie; `VLLM_BATCH_INVARIANT=1`
  is refused for the gated-DeltaNet layers. A token-identity gate would fail
  stock itself, so the gate is a logprob column (the score of a *fixed* token
  moves only by the tie width) plus the self-consistency regret, each
  calibrated on stock. Measured on this checkpoint the column itself never
  wobbled (0.0000 nats on every screened row), so the floors bind as floors —
  but the decode stream still parts near ties, which is why check 4 reports
  instead of gating.
* **Witness rows.** A row is graded by the column only if stock predicts its
  own continuation (median forced logprob ≥ −2 nats) and reproduces it within
  0.3 nats — a row where stock contradicts itself is not evidence.
* **Warm-up.** The first call at a prompt length pays lazy kernel/graph
  selection and can answer differently, so `time_plan` warms one request per
  scenario before timing, and every teacher probe is preceded by one warm
  teacher call per scenario. The build does the same.
* **Prompts are stored as offsets** into passages of real text (`*.u32`,
  little-endian uint32, read with the stdlib `array` module).
* **The engine runs under `worker_python`**; the grader venv is stdlib-only.

## Requirements

* One GB200 (180 GiB). The 52 GiB checkpoint at
  `/mnt/workspace/user/models/Qwen3.8-27B`, staged on local NVMe
  (`/tmp/q38_27b_nvme`, what `seed/bench.py` loads).
* `/mnt/workspace/user/venvs/vllm032` with vLLM 0.32.0, torch 2.13.0+cu130.
* Host gotchas, handled in the code: `GLOO_SOCKET_IFNAME=bond1` (set to eth0),
  `PYTHONPATH=/opt/venv/...` shadowing the venv (unset), slow NAS imports.
  The PYTHONPATH one is subtle on this model: `nvidia_cutlass_dsl` installs an
  *executable* `.pth` that resolves at interpreter startup, so a process
  started with the image's PYTHONPATH binds `/opt/venv`'s cutlass 4.7.1 and
  the vision tower's flash-attn cute path then finds no usable `cutlass` after
  bench.py scrubs `/opt/venv` off `sys.path`. Anything that imports `bench`
  in-process (as opposed to running a seed tool as the program) must be
  started with PYTHONPATH unset.

## Build the reference data

```
cd examples/qwen38_27b_vllm_overlay
/mnt/workspace/user/venvs/vllm032/bin/python make_refdata.py --rebuild-passages
```

Three engine loads. **Record**: per entry the timed stream `stream_reps` times
(one with `logprobs=2` for stock's top-2 gaps) and the full-context forced
column (logprob of stock's token, argmax, argmax logprob — the last two give
stock's own decode regret). **Timing** (fresh engine): every pool entry through
`grader.time_plan`, `ref_reps_per_entry` times — the frozen stock time.
**Screen** (same engine): the column `screen_reps` more times, freezing per-row
and per-position self-drift; each repeat's regret joins the per-scenario regret
calibration (worst row over every pool row and repeat, public and private).

| path | visibility | contents |
|------|------------|----------|
| `taskdata/passages.json`, `*.u32` | private | passages from `corpus` |
| `taskdata/reference.json` | private | offsets, stock ids, gaps, columns, self-drift, witness mask, per-entry stock timings, `regret_calibration` |
| `taskdata/images/` | private | the multimodal leg's image |
| `seed/refdata/...` | public | passages from `public_corpus`, two entries per shape |

Re-run for new scenarios, a new engine configuration or a new engine build —
never to "fix" a mismatch a candidate caused. `--verify` replays the frozen set
and fails on any witness row outside its allowance.

**After a rebuild, use a fresh `--run-dir`** (the driver copies taskdata into
`<run-dir>/private/` once and never refreshes it).

### Adding ONE shape without re-freezing the others

`make_refdata.py` writes `reference.json` with a **whole-file overwrite** built
from the scenarios it was given. So `--only <new shape>` against the real
`taskdata` would replace the file with a one-shape reference and silently destroy
the other sixteen. Do this instead:

```bash
# 1. add the shape to task.yaml scenarios AND seed/bench.py SCENARIOS (they must mirror)
# 2. task_addshape.yaml is task.yaml with taskdata_dir: taskdata_new and
#    public_refdata_dir: seed/refdata_new. Stage the EXISTING passages into both
#    (passages.json, code.u32, prose.u32, images/) so they are reused byte for byte.
# 3. build just the new shape into the isolated dirs:
/mnt/workspace/user/venvs/vllm032/bin/python make_refdata.py \
    --task task_addshape.yaml --only ctx240_gen16k
# 4. merge it in (backs up first; refuses on any engine/budget mismatch, and
#    refuses rows stock does not reproduce exactly):
python3 merge_refdata.py --shape ctx240_gen16k --from taskdata_new --into taskdata
python3 merge_refdata.py --shape ctx240_gen16k --from seed/refdata_new --into seed/refdata
```

Merging is valid because an entry is self-contained: its offsets index the shared
passages and its answers were frozen on those offsets. The shared RNG means an
isolated build draws different windows than a full rebuild would have — any
window is a legal prompt, and nothing about the other shapes depends on draw
order. `merge_refdata.py` records the merge in the file's `merged_shapes`.

This is how `ctx240_gen16k` was added: ~3 h for one shape instead of ~7 h for all
seventeen.

## Check the baseline

```
cd /mnt/workspace/user/iterate/v4
python3 -m speccomp.driver --task examples/qwen38_27b_vllm_overlay/task.yaml \
  --run-dir /tmp/speccomp_runs/qwen38_27b_check --check
```

## Run evolution — 50 generations, 5 plans → 2 implementations, no early stop

```
./supervise_50g.sh    # the full 50 generations, restarted on a crash
./run_50g.sh          # one driver invocation; resumable with the same RUN
```

`supervise_50g.sh` wraps `run_50g.sh`: a crash is not a stopping rule, and with
every early stop disabled the run is meant to reach generation 49. It pins
`TAG` once (the launch script's default is today's date, which across a
multi-day run would otherwise compute a *new* run dir and start over), restarts
the resumable driver, and stops on three fast failures in a row or 20 restarts.

Every sub-session (hypothesis, judge, implement, audit) runs on
`gateway/deepseek-v4.1-flash-1017` via
`/mnt/workspace/user/settings_dsflash.json`, effort `max`. The settings
`env` block is injected per subprocess, never exported — no other claude
process on the host is affected.

**The counts are CLI flags, not task.yaml fields.** Under `speccomp.driver`,
`run.generations` and `agents.count` are inert (only the legacy `simple-evolve`
orchestrator reads them). What binds:

| intent | flag / field |
|---|---|
| 50 generations | `--generations 50` |
| 5 plans per generation | `--n-children 5` — one hypothesis agent asks for exactly 5; sentinels pad to 5, so the count is guaranteed (do **not** pass `--no-sentinels`) |
| 2 implementations per generation | `--top-k 2` |
| serial implementation (one GPU) | `--workers 1`, `--num-parents 1` |
| brood mix used whole | `spec.mutations` sums to 5, `fixed: true` |

Early stopping, all off:

| mechanism | off value | note |
|---|---|---|
| plateau stop | `spec.plateau_generations=0` | `<=0` disables the rule. `min_gain=0` does **not** — it still stops on any non-increase |
| roofline stop | `spec.stop_at_roofline_fraction=1000.0` | **never 0**: `frac >= 0` is always true and would stop at generation 0. `probe_target: false` already makes the rule inert |
| barren abort | `MAX_BARREN_GENERATIONS = 10**9` | source constant in `speccomp/driver.py`, already disabled |
| warmstart | `spec.warmstart_n=0` | the default 5 implements *and benchmarks* five extra points before gen 0; with 0 the eval count is exactly 1 baseline + 50 × 2 |
| no-op gate | `spec.noop_gate=false` | file-level only here, so it could refuse for the wrong reason; still recorded |

Left on deliberately — startup guards and per-**candidate** gates, not loop
early-stops: `spec.require_profile=true` (refuses to *start* without a baseline
kernel profile; the grader profiles every candidate, so it passes),
`spec.audit` and `spec.watchdog` (refuse a cheating or off-spec-cliff candidate,
never the run).

**Budget.** One evaluation is two 27B engine loads plus two timed blocks and the
teacher probes (~65-80 min); a generation is one hypothesis pass, two serial
implements and two evaluations. The analogous `qwen38-flash-vllm-dsflash-50g`
run on this host averaged **~4.0-4.5 h per generation**, so 50 generations is
roughly **8-10 days** of exclusive GPU. Plan for a supervisor, not a terminal
session.

Resume: rerun with the same `RUN`. **On resume the driver reloads
`<run-dir>/config.yaml` and silently ignores dotted overrides** — only the
argparse flags still bind. Every stop-rule override is therefore also baked
into `task.yaml`, so the frozen config is correct from the first launch.
Stop: SIGTERM the driver (`simple-evolve stop` writes a STOP file the driver
never reads).

## Smoke test

```
cd examples/qwen38_27b_vllm_overlay
/mnt/workspace/user/venvs/vllm032/bin/python make_refdata.py \
    --task task_smoke.yaml --rebuild-passages --no-public
cd /mnt/workspace/user/iterate/v4
python3 -m speccomp.driver --task examples/qwen38_27b_vllm_overlay/task_smoke.yaml \
  --run-dir /tmp/q38_27b_smoke --check
```

## What the score measures

A candidate that fails any enforced check scores 0. Given a pass, the score is
the geometric mean over the eleven scored shapes of the geometric mean over the
three drawn prompts of `stock_time(prompt) / candidate_time(prompt)`, each time
the median of two warm repetitions. Both sides are timed in the same
evaluation (`ref_timing: per_eval`): candidate engine, then stock engine, same
plan, same `time_plan`. An evaluation is therefore two engine loads plus two
timed blocks and the probes. Per-prompt ratios, their spread and the
stock-timing source are in the feedback.

## Measured baseline

Measured on this checkpoint 2026-11-16, on the widened ten-shape set (the two
long-combination shapes re-frozen with everything else). End-to-end stock
times (median over 6 prompts per shape, frozen in
`seed/refdata/reference.json`'s `stock_wall_s`): chat_1k 5.94s, prefill_4k
0.55s, ctx_32k 19.32s, ctx_128k 11.03s, ctx_240k 20.36s, gen_16k 95.58s,
ctx128_gen8k 59.70s, batch8_2k 7.18s, batch4_32k 26.18s, mm_1024 1.87s.
Per-kernel shares are
in `task.yaml`'s `measured_profile` (from `seed/devprofile.py`): GPU idle
0.7-3.8% everywhere (host-side ceiling 1.021x geomean), GEMMs 69-84% of device
time, attention rising to 18.9% at 240k, the GDN linear-attention chain 4-8%,
batch-1 decode sitting on the ~6 ms weight-read floor at 5.9-7.2 ms/token and
~520 kernel launches per token. Reproducibility: every screened row showed
0.0000 nats self-drift, and `probe_determinism.py` passes with the contract
floors unchanged.

`seed/bench.py` does **not** compute its speedups from frozen
`stock_wall_s`: on the source task a stale frozen stock time read the
unmodified engine as 1.18x locally while the grader scored it 1.005x, the same
defect `ref_timing: per_eval` removed from the grader. bench.py times stock
vLLM on the host itself: before an overlay run, any shape without a cached
stock time younger than `Q38_STOCK_TTL_S` (default 2 h) is timed by a
`--no-overlay --timing-only` child under the same GPU lock, and the per-entry
times are cached in `Q38_STOCK_CACHE`
(`/tmp/qwen38_27b_local_stock.json`, keyed by vLLM build, engine config,
checkpoint, shape and prompt), shared by every agent on the host.
`--no-overlay` runs refresh it, `--remeasure-stock` forces a new measurement,
`--frozen-stock` keeps the old comparison and labels it as not a speedup.

## Notes for future edits

* The engine configuration lives in `grader.args.engine` and is mirrored in
  `seed/bench.py`'s `ENGINE` dict (and its `SCENARIOS`). Change both.
* `_worker.py` is self-contained (stdlib + torch/vllm) on purpose: it runs
  under the vllm venv, which does not have the grader package installed.
* The worker repoints fd 1 at stderr and speaks JSON on a dup'd fd; vLLM logs
  on stdout and would corrupt the protocol.
* The gate cannot see a **result cache** (the pool is fixed); `spec.audit` is
  the gate for that.
* **Do not shrink the teacher context.** It is what puts multi-chunk prefill
  inside the gate; if memory is tight, lower `gpu_memory_utilization` further
  rather than truncating.
* **Probe FULL_AND_PIECEWISE before changing the cudagraph mode.** The old
  checkpoint graph-captured short prefill chunks wrongly; this one is unprobed,
  and every shape is still sized so its prompt and teacher probe end in a full
  chunk or one longer than 2048 tokens (`ctx_128k` = 128000,
  `ctx_240k` = 240000), with `make_refdata.py` refusing a shape that does not
  (`short_tail_chunks`).
* The budget numbers live in `grader.args`; `make_refdata.py` copies them into
  `reference.json` under `budget` so `bench.py` grades locally with the same
  ones. Change them in one place and rebuild.
* `spec.probe_target` and the roofline stop are off: a floor from
  `total_params` would be a confident wrong number for a recurrent-state
  model, and the MTP + vision legs have no clean roofline.
