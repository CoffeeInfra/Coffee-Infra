# H3 champion vs original MiniMax-H3 — 12-shape grid

Measured 2026-11-30 on one GB200 (sm_100, driver 580.105.08, CUDA 13.0).

Three configs, each in its own process (one H3 partition is ~116 GiB on a 185 GiB device):

| config | what it is | steps | load |
|---|---|---|---|
| **stock** | original MiniMax-H3, dense attention, no adapter/overlay | 50 | 42.9s |
| **seed** | FastH3 4-step DMD2 student + VSA sparse attention | 4 | 37.4s |
| **champion** | seed + round-1 champion overlay `517dcbe0` (7 modules) | 4 | 39.8s |

One warm-up then 2 timed reps, median reported. Same prompt and seed (1010000) everywhere.

## Results

| shape | aspect | stock s | seed s | champion s | seed × | **champion ×** | evolution × |
|---|---|---:|---:|---:|---:|---:|---:|
| 448×256 / 4s | 16:9 | 8.27 | 1.65 | 1.09 | 5.00 | **7.61** | 1.520 |
| 672×384 / 4s | 16:9 | 19.04 | 3.59 | 2.30 | 5.31 | **8.26** | 1.556 |
| 832×480 / 4s | 16:9 | 32.26 | 5.42 | 3.54 | 5.95 | **9.10** | 1.530 |
| 1024×576 / 4s | 16:9 | 52.48 | 7.48 | 4.88 | 7.02 | **10.76** | 1.533 |
| 1344×768 / 4s | 16:9 | 112.79 | 13.40 | 8.43 | 8.42 | **13.39** | 1.591 |
| 832×480 / 8s | 16:9 | 68.31 | 10.63 | 6.34 | 6.43 | **10.77** | 1.675 |
| 1344×768 / 8s | 16:9 | 277.71 | 25.78 | 15.74 | 10.77 | **17.65** | 1.638 |
| 1344×768 / 12s | 16:9 | 566.05 | 39.87 | 25.50 | 14.20 | **22.20** | 1.563 |
| 256×448 / 4s | 9:16 | 8.39 | 1.53 | 1.06 | 5.49 | **7.91** | 1.442 |
| 576×1024 / 4s | 9:16 | 52.54 | 7.45 | 4.95 | 7.05 | **10.62** | 1.506 |
| 480×480 / 4s | 1:1 | 17.63 | 3.66 | 2.26 | 4.82 | **7.81** | 1.622 |
| 768×768 / 4s | 1:1 | 52.87 | 7.39 | 4.87 | 7.15 | **10.86** | 1.519 |
| **geomean** | | | | | **6.93** | **10.78** | **1.557** |

`evolution ×` = seed / champion — the part the search earned, with the distillation and
sparse-attention wins already banked in the seed.

## What the grid says

1. **Total speedup grows with sequence length**: 7.61× at 448×256/4s
   up to 22.20× at 1344×768/12s. Two effects compound — per-request fixed cost
   amortises, and VSA block-sparse attention only pays on a long sequence (measured
   crossover ~96768 latent tokens).

2. **The evolution's own gain is uniform**: 1.442×–1.675× across a
   68× range of request sizes, every resolution, all three aspect ratios and all three
   durations. That is the signature of general runtime engineering, not shape-specific
   specialisation — a patch tuned to one shape would show a spike there and ~1.0 elsewhere.

3. **Aspect ratio is not a factor**: 576×1024 (9:16) and 768×768 (1:1) land on the same
   curve as their 16:9 equivalents at equal token count.

## Measurement caveats

- Configs run in **separate blocks** with a model load between them, so between-block
  variation is not cancelled by repeating inside a block. Measured on this box:
  candidate spread 0.64%, reference spread 2.75%. The 7–22× totals and the ~1.5×
  evolution gain are far outside that; differences of a few percent between nearby
  champions are **not** resolved by this test.
- Within-block spread here: stock 0.0–2.7%, seed 0.7–13.2%, champion 0.1–4.6%.
  The seed's 13.2% is on the 1.65 s request, where jitter is a large fraction.
- Champion output is **bit-identical** to the seed (LPIPS / mel / video_rmse all 0),
  verified by the grader. This benchmark times only; it does not re-check quality.
- `stock` here is the original dense 50-step model. It is NOT NVIDIA Sol-H3; that
  deployment's published figures are latency-only on a B300 and are not comparable.
