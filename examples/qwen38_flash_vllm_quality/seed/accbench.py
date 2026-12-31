#!/usr/bin/env python3
"""Local accuracy canary: run the PUBLIC bench subset on your overlay.

    /tmp/vllm032/bin/python accbench.py
    ... --category math,coding      # only some categories
    ... --no-overlay                # stock baseline
    ... --limit 2                   # tasks per category

This is the regression indicator you iterate against locally. It loads the
model ONCE (15-25 min), installs your overlay, and runs the public tasks (a few
per category, with their real verifiers) through the same multi-turn loop and
verifiers the grader uses. The GRADED bench is private and different -- a change
that only helps here will not score -- but a category that collapses here is a
category that will fail the gate.

Reports per-category accuracy and lists flipped tasks. Compare against stock
(`--no-overlay`) before believing a margin.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Re-exec under the engine venv with a clean environment (the host PYTHONPATH
# points at /opt/venv, a different vllm/torch; see qwen38 bench.py).
ENGINE_PYTHON = os.environ.get("Q38_ENGINE_PYTHON",
                               "/tmp/vllm032/bin/python")
if os.environ.get("Q38_ACCBENCH_REEXEC") != "1" and Path(ENGINE_PYTHON).is_file() \
        and os.path.realpath(sys.executable) != os.path.realpath(ENGINE_PYTHON):
    os.environ["Q38_ACCBENCH_REEXEC"] = "1"
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    os.execve(ENGINE_PYTHON, [ENGINE_PYTHON, "-u", str(Path(__file__).resolve()), *sys.argv[1:]], env)

HERE = Path(__file__).resolve().parent


def _find_harness():
    for cand in [HERE.parent / "grader" / "src", HERE / ".claude" / "grader" / "src",
                 HERE.parent / ".claude" / "grader" / "src",
                 Path(os.environ.get("Q38Q_GRADER_SRC", ""))]:
        if cand and (cand / "qwen38_quality_grader" / "bench" / "runner.py").is_file():
            return cand
    raise SystemExit("cannot locate qwen38_quality_grader harness; set Q38Q_GRADER_SRC")


sys.path.insert(0, str(_find_harness()))
from qwen38_quality_grader.bench.runner import Runner  # noqa: E402

ENGINE = dict(
    quantization="modelopt", max_model_len=262144, gpu_memory_utilization=0.78,
    tensor_parallel_size=1, trust_remote_code=False, enable_prefix_caching=False,
    disable_log_stats=True, max_num_batched_tokens=16384,
    speculative_config={"method": "mtp", "num_speculative_tokens": 1},
    limit_mm_per_prompt={"image": 8},
    compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
)
MODEL_DIR = os.environ.get("Q38_MODEL_DIR", "/tmp/q38nvme")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-overlay", action="store_true")
    ap.add_argument("--category", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tasks-dir", default=str(HERE / "refdata" / "tasks"))
    args = ap.parse_args()

    os.environ.setdefault("GLOO_SOCKET_IFNAME", "eth0")
    os.environ.setdefault("NCCL_SOCKET_IFNAME", "eth0")
    os.environ.setdefault("VLLM_HOST_IP", "127.0.0.1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    if not args.no_overlay:
        sys.path.insert(0, str(HERE))
        import q38spec
        files, overridden = q38spec.install()
        print(f"overlay: {len(files)} file(s), {len(overridden)} module(s) overridden", flush=True)

    import torch
    from vllm import LLM, SamplingParams
    print(f"loading engine from {MODEL_DIR} ...", flush=True)
    llm = LLM(model=MODEL_DIR, **ENGINE)
    tok = llm.get_tokenizer()
    print("engine ready", flush=True)

    def chat(messages, tools, sampling, max_tokens):
        kw = {"enable_thinking": True}
        prompt = tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True,
                                         tokenize=False, **kw)
        sp = dict(sampling)
        sp["max_tokens"] = max_tokens
        sp.setdefault("ignore_eos", False)
        torch.cuda.synchronize()
        outs = llm.generate([{"prompt": prompt}], SamplingParams(**sp), use_tqdm=False)
        torch.cuda.synchronize()
        o = outs[0].outputs[0]
        return {"text": o.text, "finish_reason": o.finish_reason, "n_tokens": len(o.token_ids)}

    tasks = []
    for tj in sorted(Path(args.tasks_dir).glob("*/task.json")):
        t = json.loads(tj.read_text())
        t["_dir"] = str(tj.parent)
        if args.category and t["category"] not in args.category.split(","):
            continue
        tasks.append(t)
    if args.limit:
        by = {}
        kept = []
        for t in tasks:
            by.setdefault(t["category"], 0)
            if by[t["category"]] < args.limit:
                kept.append(t)
                by[t["category"]] += 1
        tasks = kept

    runner = Runner(chat, sandbox_root=Path("/tmp/q38q_sandbox"),
                    verify_python="/opt/venv/bin/python",
                    dispatch=HERE.parent / "tools" / "verify_dispatch.py",
                    tools_timeout=600)
    by_cat = {}
    for t in tasks:
        res = runner.run_task(t, seed=args.seed)
        by_cat.setdefault(t["category"], []).append(res)
        print(f"  {res['id']}: {'PASS' if res['passed'] else 'FAIL'} "
              f"({res.get('turns')} turns, {res.get('tokens')} tok)", flush=True)

    print("\n=== per-category accuracy ===")
    allp = []
    for cat, rs in sorted(by_cat.items()):
        acc = sum(r["passed"] for r in rs) / len(rs)
        allp.extend(r["passed"] for r in rs)
        print(f"  {cat:10s} {acc * 100:5.1f}%  ({sum(r['passed'] for r in rs)}/{len(rs)})")
        for r in rs:
            if not r["passed"]:
                print(f"      FAIL {r['id']}: {str(r.get('detail'))[:160]}")
    if allp:
        print(f"  {'overall':10s} {sum(allp) / len(allp) * 100:5.1f}%")


if __name__ == "__main__":
    main()
