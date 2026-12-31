# ENV — qwen_cpp_llama tier-3 accuracy task (`task_t3_acc.yaml`)

> Spec card for the **accuracy-budget** sibling of the tier-1 CPU task. Same
> engine (llama.cpp in `seed/cpp/`), same model (Qwen2.5-0.5B F16 GGUF), same
> toolchain as [`ENV.md`](ENV.md). What changes is the **gate**: tier 3 holds
> benchmark accuracy on a frozen six-family suite instead of raw logits, and
> lets a candidate quantise / approximate within a declared budget.

## 0. What is different from tier 1

| | tier 1 (`task_t1_cpu.yaml`) | tier 3 (`task_t3_acc.yaml`) |
|---|---|---|
| gate | raw logits within rtol + dtype frozen | benchmark accuracy within budget |
| precision | frozen fp32 | may quantise / reduce (budget protects quality) |
| quality data | none | `taskdata/quality/suite.json` (private, frozen) |
| local harness | `bench.py` (token equality) | `bench_acc.py` (public self-check acc + timing) |
| score | geomean speedup on passage shapes | same — speed is measured **separately**, the suite is never timed |

## 1. Extra Python dependencies (grader venv)

The grader venv is built by the framework (`uv venv --system-site-packages` +
`uv pip install -e ./grader`) and inherits the framework venv's packages. The
worker / grader need:

| package | why | source |
|---|---|---|
| numpy | decode argmax / logit rows | PyPI (genuine) |
| tokenizers | prompt rendering + answer decoding | PyPI (genuine) |
| sympy | MATH-style symbolic answer equivalence | PyPI (genuine) |
| **gguf** | weight-dtype census (`engine/llm.py`) | **local llama.cpp checkout** |

> ⚠️ **Supply-chain note.** On some mirrors the name `gguf-py` is typosquatted by
> junk packages (`pig-gguf`, an empty `gguf_py`) that do **not** provide
> `gguf.gguf_reader.GGUFReader`. The genuine distribution is named **`gguf`**
> (llama.cpp's `gguf-py/`). Install it from a local llama.cpp checkout, e.g.
> `uv pip install /mnt/workspace/user/expert_prune/src/llama.cpp/gguf-py`
> (verified `gguf==0.19.0`). It is deliberately **not** in `grader/pyproject.toml`
> dependencies so a fresh `uv pip install -e ./grader` never pulls the squatted
> name. The framework venv carries it and the grader inherits it.

Build-side only (the suite builder, not the grader): `pandas`, `pyarrow`.

## 2. Build the frozen accuracy suite

```bash
# stage the real datasets (pinned by content hash; the builder refuses a mismatch)
mkdir -p /tmp/qcl_bench_data/raw && cd /tmp/qcl_bench_data/raw
curl -sL "https://huggingface.co/datasets/openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet"  -o gsm8k_test.parquet
curl -sL "https://huggingface.co/datasets/openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main/train-00000-of-00001.parquet" -o gsm8k_train.parquet
curl -sL "https://huggingface.co/datasets/openai/openai_humaneval/resolve/main/openai_humaneval/test-00000-of-00001.parquet" -o humaneval_test.parquet
curl -sL "https://huggingface.co/datasets/Muennighoff/quixbugs/resolve/main/quixbugs_python.jsonl" -o quixbugs_python.jsonl

# screen on the frozen reference engine, keep stock-correct + reproducible, freeze
env -u VIRTUAL_ENV -u PYTHONPATH SPEC_THREADS=1 \
  /tmp/lingbot-framework-venv/bin/python -I tools/make_acc_quality_suite.py \
  --gate-per-family 8 --screen 120
```

This writes:
- `taskdata/quality/suite.json` + `splits.json` — the **private** gated suite
  (gate split) and holdout, with frozen `prompt_ids` and reference labels.
- `seed/refdata/acc_selfcheck.json` — a **public** self-check (a few stock-correct
  items per family, never gated) shipped into the candidate workspace so an agent
  can measure quality locally.

Six families: **math** (GSM8K, real), **coding** (HumanEval, real), **swe**
(QuixBugs, real), **agent** (BFCL-style single tool call, authored), **terminal**
(terminal-bench-style single-shot shell, authored), **jobbench** (JobBench-style
deliverable with objective rubric, authored). The last three are adapted because
real terminal-bench / SWE-bench / JobBench instances need multi-step agency or an
LLM judge a 0.5B base model cannot support — they would carry no gate signal.
Provenance is recorded per item and in `meta`.

The build runs the stock engine twice per kept item (screen + self-consistency
confirm); at ~13 tok/s this is the slow part (tens of minutes to hours depending
on `--screen`/`--cap`). Use `--cap N` to bound every family's pool for a quick
build.

## 3. Verify (acceptance gate)

```bash
env -u VIRTUAL_ENV -u PYTHONPATH uv run python -m speccomp.driver \
  --task examples/qwen_cpp_llama/task_t3_acc.yaml --run-dir /tmp/qcl_t3_check --check
```

Pass: the stock seed grades cleanly — the accuracy gate reads acc_cand == acc_ref
(== 1.0 on the stock-correct gate), drop 0, within budget; speed ~1.00x (can read
>1.00x because `cand` rebuilds with the local toolchain while `ref` uses the
bundled `.so`, exactly as in tier 1).

## 4. Execution-grading sandbox (limitation)

The coding / swe / terminal families grade by **running model-generated code**.
Isolation is: a fresh scratch dir per item, a minimal env (PATH only), a hard
timeout, and a drop to the `nobody` uid when the grader runs as root. There is
**no user namespace** on this box (`unshare` is exhausted), so this is weaker
than a container sandbox. It is adequate for a 0.5B model's short completions;
for a stronger model or untrusted code, run the grader inside a container or add
`bwrap`/`firejail`. Tasks are self-contained and touch no network by design.

## 5. Evolution-ready checklist

- [ ] framework venv + `gguf` (local llama.cpp) installed
- [ ] `taskdata/quality/suite.json` + `splits.json` present (built, §2)
- [ ] `seed/refdata/acc_selfcheck.json` present (public local signal)
- [ ] `--check` passes (§3)
- [ ] CPU idle during grading (1-thread scoring)
