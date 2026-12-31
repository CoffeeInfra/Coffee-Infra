<h1 align="center">☕ Coffee-Infra</h1>

<p align="center"><b>One coffee cost. Up to 700× faster inference.</b></p>
<p align="center"><sub>Your personal infra engineer — any model × any device × any inference framework</sub></p>

<p align="center">
  <b>English</b> · <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">📌 <b>This is just a fun open-source tool — not a paper, not a submission to any conference or journal.</b></p>

<p align="center">
  <a href="#evolution-results">Results</a> ·
  <a href="#running-it-all-delegated-to-an-agent">Running it</a> ·
  <a href="#building-your-own-acceleration-example">Build your own example</a> ·
  <a href="#docs">Docs</a>
</p>

**Coffee-Infra** is a **harness built on top of Claude Code** that systematically
accelerates inference for any model × framework × device — vLLM, llama.cpp, diffusers, MLX,
or a custom package. Cheap LLM agents run in a generational evolution loop scored only on
**measured wall-clock speedup**: lossless (identical outputs) on the mainline, or lossy
within a quality budget.

We don't chase kernel-level wins — a local speedup often disappears once it's back in the
full system (the bottleneck isn't there, or dispatch / sync / layout overhead eats it). We
do **system-level, measurement-driven specialization**: measure where this machine, this
model and this workload actually spend time, then attack only the critical path.

## Evolution results

Split into robotics and everything else; one row per "model × device × platform". **Lossless** = best result under the strict
contract; **Lossy** = best result within the quality budget. Each speedup cell carries the
headline number and, underneath, the measured stock → champion change (LLM: decode tok/s;
content generation: time per generation; robotics: per-action-chunk time). Speedups are the
geomean over all scored shapes; ≈ marks derived values.

> 📌 **Note:** Trajectory links require desensitization before they can be made public.

| <sub>Tier</sub> | <sub>Invariant</sub> | <sub>Meaning</sub> |
|---|---|---|
| <sub>tier-1</sub> | <sub>raw outputs (logits)</sub> | <sub>bit-exact within a 1e-4 tolerance; the engine's own noise is measured first</sub> |
| <sub>tier-2</sub> | <sub>delivered artifact (**lossless mainline**)</sub> | <sub>identical token IDs / pixels / action bytes; the computation underneath is free to change</sub> |
| <sub>tier-3</sub> | <sub>quality budget (**lossy**)</sub> | <sub>outputs may change while success rate / accuracy / perceptual metrics stay in budget</sub> |

**🤖 Robotics**

| Model | Device / Platform | Tier-2: Lossless | Tier-3: Lossy | Backend | Trajectory |
|---|:---:|---|---|:---:|:---:|
| **LingBot-VA**<br><sub>video-action world model</sub> | GB200 | **8.77×**<br><sub>action chunk ≈8.6 s → ≈1.0 s</sub> | **722.76×**<br><sub>action chunk 12.5 s → 17 ms</sub> | Qwen-Flash-Next | [link][drive] |
| | | | **400.58×**<br><sub>action chunk 12.5 s → 31 ms</sub> | DeepSeek-Flash | [link][drive] |
| | | | **400.6×**<br><sub>action chunk 12.5 s → 31 ms</sub> | Qwen4-Max | [link][drive] |
| **FastWAM**<br><sub>world-action model</sub> | GB200 | **2.57×**<br><sub>action chunk ≈18 ms → ≈7.0 ms</sub> | **6.75×**<br><sub>action chunk ≈18 ms → ≈2.7 ms</sub> | Qwen4-Max | [link][drive] |
|  | RTX 4090 | **3.99×** | — | DeepSeek-Flash | [link][drive] |
| **Pi0.5**<br><sub>robot policy</sub> | Jetson | **4.2×** | — | DeepSeek-Flash | [link][drive] |
|  | RTX 4090 | **5.7×** | — | DeepSeek-Flash | [link][drive] |
| **Small policy model**<br><sub>robot policy</sub> | RTX 4090 | **≈6×** | — | DeepSeek-Flash | [link][drive] |

**💬 LLM & content generation**

| Model | Device / Platform | Tier-2: Lossless | Tier-3: Lossy | Backend | Trajectory |
|---|:---:|---|---|:---:|:---:|
| **Qwen4-35A3B**<br><sub>MoE LLM · TBD</sub> | Chinese NPU (AX8860P)<br><sub>SgLang</sub> | **6.5×**<br><sub>decode 20 → 130 tok/s<br>prefiling 120 → 4k tok/s</sub> | — | DeepSeek-Flash | [link][drive] |
| **Qwen2.5-0.5B**<br><sub>dense LLM</sub> | ARM CPU<br><sub>NVIDIA Grace · 1 thread · llama.cpp</sub> | **3.05×**<br><sub>4.6 → 16.0 tok/s, b1</sub> | **4.45×**<br><sub>2.7 → 12.3 tok/s, b1</sub> | GLM-5.3 | [link][drive] |
| **Ling-Tiny-3**<br><sub>8B-MoE LLM</sub> | MacBook Air M5<br><sub>Metal + MLX</sub> |  — | **3×**<br><sub>50 → 160 tok/s</sub> | DeepSeek-Flash | [link][drive] |
| **Qwen3.8-Flash-Next**<br><sub>NVFP4 LLM</sub> | GB200<br><sub>vLLM 0.32</sub> | **1.13×**<br><sub>16k decode ≈343 → 397 tok/s<br>4k prefill ≈8.5k → 10.2k tok/s</sub> | — | Opus-5 | [link][drive] |
| **MiniMax-H3**<br><sub>video + audio</sub> | GB200<br><sub>vLLM-Omni + FastH3-VSA</sub> | — | **22.2×**<br><sub>vs original stock<br>1344×768 12s video: 566 s → 25.5 s</sub> | Qwen4-Max | [link][drive] |
| **Qwen-Image-2.1**<br><sub>text-to-image</sub> | GB200<br><sub>diffusers</sub> | — | **3.04×**<br><sub>1024² 20-step image: 1.67 s → 0.44 s</sub> | Opus-5 | [link][drive] |

[drive]: https://drive.google.com/drive/folders/1oYRFV0WONAfEUtOZHLIWRlcudiqKwVj7?usp=sharing

---


<p align="center">
  <a href="报告/Bayesian-RSI-推理系统加速.html"><img src="assets/ladder-lingbot.svg" width="49%" alt="LingBot-VA: 49 generations to 400.6×"/></a>
  <a href="报告/Bayesian-RSI-推理系统加速.html"><img src="assets/ladder-fastwam.svg" width="49%" alt="FastWAM: lossless 16 gens + quality 40 gens to 6.75×"/></a>
</p>
<p align="center">
  <a href="报告/Bayesian-RSI-推理系统加速.html"><img src="assets/ladder-arm-cpu.svg" width="49%" alt="ARM-CPU decode: lossless tier-1, then easy gate 4.45× / MATH gate 2.47×"/></a>
  <a href="报告/Bayesian-RSI-推理系统加速.html"><img src="assets/ladder-qwen-image.svg" width="49%" alt="Qwen-Image: 50 generations to 3.04× under the LPIPS+CLIP gate"/></a>
</p>

## Running it (all delegated to an agent)

Install an agent with shell access (Claude Code recommended) and paste the prompts below in order.

> **Plan & model advice**: Aliyun Bailian agent plan (personal Pro) recommended; Zhipu optional; Claude / OpenAI if budget allows; ByteDance plans not recommended (poor stability). Build environments with a max-tier model at the highest reasoning effort (e.g. Qwen4-max, xhigh/max); run evolution sub-sessions on a cheap model (e.g. DeepSeek-Flash, max effort).

### ① Framework environment

Shared by all tasks: Python ≥3.11, git, uv, Claude CLI, framework venv. Install clues are in [`SETUP.md`](SETUP.md).

> There is an RSI system in `<repo path>`. First take a look at what it is. Then follow the
> clues in SETUP.md to configure the environment on this machine so the system runs
> correctly. Note: the original system was installed on a GB200 box, so you may need to
> adapt it to this machine.

### ② Example environment (and start evolving)

Each task rebuilds its own engine environment per `examples/<case>/ENV.md`: the engine
(vLLM / diffusers / custom package) and weights are too large and hardware-specific to ship,
and evolution needs **hot modification** — a **Python overlay** (import-time shadowing) plus
**CUDA kernels** (nvcc for the local arch, loaded via ctypes) — so agent changes take effect
inside the running engine. Generic runbook: [`examples/ENGINE_ENV.md`](examples/ENGINE_ENV.md).

> This is the `<task, e.g. LingBot-VA>` task. Follow the clues in `examples/<case>/ENV.md`
> to set up the acceleration example for `<model>` on this machine's `<GPU model>`. Note:
> the original system was installed on a GB200, so some recorded timings may differ from
> this machine's results. Restore an example in which the RSI system can modify CUDA
> kernels + the Python overlay. Once it's built, start evolving: 20 generations in total,
> 5 plans and 2 implementations per generation, all early-stopping disabled, and the
> contract set to token-exact. Use `<xxx_deepseek.json>` — note: only the sub-sessions use
> this model (a local backend-LLM swap); leave the outer session's model configuration
> untouched.

Before evolution, the agent must pass the **acceptance gate**: `driver --check` grades the
stock engine against itself and must read ≈1.00× (no tokens spent). While running:
`tail -f <run_dir>/status.txt`; stop = interrupt; resume = re-run the same `--run-dir`;
extract champions with `examples/extract_champion.py`.

## Building your own acceleration example

An example is five things (copy [`examples/lingbot_va/`](examples/lingbot_va/) or [`examples/fastwam/`](examples/fastwam/)):

1. **`seed/`** — starting git repo: overlay finder + empty `overlay/` (Python/Triton) + `kernels/` (CUDA/C++) + `bench.py` local A/B harness;
2. **`grader/`** — private grader: random prompt draws, token-level quality gate, A-B-A paired timing, geomean speedup (hidden from agents);
3. **`taskdata/`** — private prompt pool + frozen stock reference digests (`make_refdata.py`);
4. **`task.yaml`** — contract (`equivalence: token_exact`), scored/off-spec shapes, grader args, audit & watchdog, sentinels, sub-session model config;
5. **`ENV.md` + lock file** — environment spec card, so anyone (or any agent) can rebuild it on any machine.

**Choosing a contract**: `token_exact` has the hardest gate and cheapest grading (sha256
compare) — start here; `quality_budget` needs a real quality metric (LIBERO success rate,
benchmark accuracy, …) and costs more to grade, but unlocks the big levers — fewer steps /
quantization / caching (the 400× above). Keep task data and grader cases diverse across
input/output lengths: it prevents overfitting and tests whether the quality gate holds.

> I want to losslessly accelerate `<model>` on `<device>` running `<inference
> framework/engine>`. Following `examples/lingbot_va/`, build `examples/<my_case>/`: set up
> the engine environment and write its ENV.md; build both hot-modification surfaces in
> seed/ (Python overlay + CUDA kernels; shapes they don't cover must fall back to the stock
> path); write the private grader (random prompts, token-exact gate, A-B-A paired timing);
> freeze stock references with make_refdata.py; write task.yaml (token_exact contract,
> off-spec shapes, audit). Acceptance: `driver --check` reads ≈1.00×. Then evolve: 20
> generations, 5 plans + 2 implementations each, early stopping off, sub-sessions on
> `<settings.json>`.

## Docs

| Doc | Scope |
|---|---|
| [`SETUP.md`](SETUP.md) | Framework environment setup (written for agents) |
| [`examples/ENGINE_ENV.md`](examples/ENGINE_ENV.md) | Generic engine-environment runbook + pitfall catalog |
| `examples/<case>/ENV.md` / `README.md` | Per-task environment card / workload & contract |
