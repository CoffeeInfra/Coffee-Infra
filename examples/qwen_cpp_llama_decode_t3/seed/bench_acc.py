#!/usr/bin/env python3
"""Local quality + timing harness for the tier-3 accuracy task. `python3 bench_acc.py`

Two signals, neither is the score:

  * TIMING of the speed shapes (b1_chat, b4_batch) against the frozen seed times
    in refdata/reference.json — a smoke ratio, like bench.py.
  * ACCURACY on the PUBLIC self-check set in refdata/acc_selfcheck.json. These
    are stock-correct questions, NOT the graded gate (the gate is private). A
    candidate that quantises or approximates can watch its accuracy here move
    before spending a grade. Every self-check item is one stock answered
    correctly, so "lost" counts how many a candidate broke.

This file is self-contained (no grader import) so it runs in any candidate
worktree. Its grading mirrors the grader's quality.py / execgrade.py; the grader
is the source of truth for the score, this is a local signal.

It does NOT rebuild C++ unless --build is given (construction is untimed).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
THREADS = int(os.environ.get("SPEC_THREADS", "1"))
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, str(THREADS))

SHAPES = {
    "b1_chat": {"batch": 1, "prompt_len": 224, "max_new_tokens": 16},
    "b4_batch": {"batch": 4, "prompt_len": 128, "max_new_tokens": 8},
}
SAMPLING = {"temperature": 0.0, "ignore_eos": True}


def local_prompts(batch, prompt_len):
    out = []
    for b in range(batch):
        base = 1000 + 7919 * b
        out.append([(base + 37 * i) % 150000 + 1 for i in range(prompt_len)])
    return out


# --- compact grading (mirrors the grader; local signal only) ----------------

_NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def extract_number(text):
    if "####" in text:
        text = text.split("####")[-1]
    f = _NUM.findall(text)
    return f[-1].replace(",", "").rstrip(".") if f else None


def numbers_equal(p, g):
    if p is None:
        return False
    try:
        return abs(float(p) - float(g)) < 1e-6
    except ValueError:
        return p == g


def extract_boxed(text):
    idx = text.rfind("\\boxed")
    if idx == -1:
        return None
    i = text.find("{", idx)
    if i == -1:
        return None
    depth = 0; start = i + 1
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[start:j]
    return None


def _norm_math(s):
    s = s.strip().strip("$").replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\,", "").replace(" ", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    return s


def math_equal_local(p, g):
    if p is None:
        return False
    if numbers_equal(p, g):
        return True
    if _norm_math(p) == _norm_math(g):
        return True
    try:
        import sympy as sp
        pe = sp.sympify(_norm_math(p).replace("\\frac", "frac"), rational=True)
        ge = sp.sympify(_norm_math(g).replace("\\frac", "frac"), rational=True)
        return sp.simplify(pe - ge) == 0
    except Exception:
        return False


def truncate(text, stops):
    cut = len(text)
    for s in stops or []:
        i = text.find(s)
        if i != -1:
            cut = min(cut, i)
    return text[:cut]


def extract_code(text):
    m = re.search(r"```(?:python|py|bash|sh|json)?\s*\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1)
    m = re.search(r"```(.*?)```", text, re.DOTALL)
    return m.group(1) if m else text


def _run(argv, cwd, timeout=20):
    env = {"PATH": "/usr/bin:/bin", "HOME": str(cwd), "LANG": "C.UTF-8"}
    try:
        p = subprocess.run(argv, cwd=str(cwd), env=env, timeout=timeout,
                           capture_output=True, text=True)
        return p.returncode
    except Exception:
        return 125


def grade_code(answer, g):
    d = Path(tempfile.mkdtemp(prefix="bench_acc_"))
    try:
        (d / "solution.py").write_text(g.get("prefix", "") + answer)
        harness = ("import importlib.util, sys, traceback\n"
                   "spec=importlib.util.spec_from_file_location('solution','solution.py')\n"
                   "mod=importlib.util.module_from_spec(spec)\n"
                   "try:\n spec.loader.exec_module(mod)\n"
                   "except Exception:\n traceback.print_exc(); sys.exit(1)\n"
                   "globals().update({k:getattr(mod,k) for k in dir(mod) if not k.startswith('__')})\n"
                   + g["tests"])
        (d / "harness.py").write_text(harness)
        return _run(["/usr/bin/python3", "-I", "harness.py"], d) == 0
    finally:
        import shutil
        shutil.rmtree(d, ignore_errors=True)


def grade_bash(answer, g):
    d = Path(tempfile.mkdtemp(prefix="bench_acc_"))
    try:
        for name, content in (g.get("fixtures") or {}).items():
            (d / name).write_text(content)
        (d / "task.sh").write_text(answer.strip() + "\n")
        if _run(["/bin/bash", "task.sh"], d) != 0:
            return False
        (d / "check.py").write_text(g["checks"])
        return _run(["/usr/bin/python3", "-I", "check.py"], d) == 0
    finally:
        import shutil
        shutil.rmtree(d, ignore_errors=True)


def grade_toolcall(answer, g):
    body = extract_code(answer).strip()
    for cand in (body, answer):
        m = re.search(r"\{.*\}", cand, re.DOTALL)
        if not m:
            continue
        try:
            obj = json.loads(m.group(0))
        except Exception:
            continue
        name = obj.get("name") or obj.get("function")
        args = obj.get("arguments") or obj.get("parameters") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        if name and name.split(".")[-1] == g["name"].split(".")[-1]:
            ok = all(k in args and str(args[k]).strip().lower() == str(v).strip().lower()
                     for k, v in (g.get("arguments") or {}).items())
            if ok:
                return True
    return False


def grade_rubric(answer, g):
    passed = 0
    for c in g.get("checks") or []:
        t = c.get("type")
        if t == "contains":
            ok = c["value"].lower() in answer.lower()
        elif t == "regex":
            ok = re.search(c["value"], answer, re.I | re.S) is not None
        elif t == "number":
            ok = numbers_equal(extract_number(answer), str(c["value"]))
        else:
            ok = False
        passed += bool(ok)
    return passed >= g.get("min_pass", len(g.get("checks") or []))


def grade_item(it, text):
    k = it["kind"]
    g = it.get("grade") or {}
    text = truncate(text, it.get("stops"))
    if k == "gen_num":
        return numbers_equal(extract_number(text), it["gold"])
    if k == "gen_math":
        pred = extract_boxed(text) or extract_number(text)
        return math_equal_local(pred, it["gold"])
    if k in ("gen_code", "gen_patch"):
        return grade_code(text, g)
    if k == "gen_bash":
        return grade_bash(text, g)
    if k == "gen_toolcall":
        return grade_toolcall(text, g)
    if k == "gen_rubric":
        return grade_rubric(text, g)
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.environ.get(
        "SPEC_MODEL_DIR", "/mnt/workspace/user/models/Qwen2.5-0.5B"))
    ap.add_argument("--lib-dir", default=os.environ.get("SPEC_LIB_DIR", ""))
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--no-acc", action="store_true")
    ap.add_argument("--no-timing", action="store_true")
    args = ap.parse_args()

    sys.path.insert(0, str(HERE))
    from engine import LLMEngine
    from tokenizers import Tokenizer

    kwargs = {"model_dir": args.model_dir}
    if args.lib_dir:
        kwargs["lib_dir"] = args.lib_dir
    elif not args.build:
        for cand in (HERE / "build" / "bin", HERE.parent / "build" / "bin"):
            if (cand / "libllama.so").exists():
                kwargs["lib_dir"] = str(cand)
    t0 = time.perf_counter()
    engine = LLMEngine(**kwargs)
    print(f"construction (incl. any build): {time.perf_counter()-t0:.1f}s (untimed)")
    tok = Tokenizer.from_file(str(Path(args.model_dir) / "tokenizer.json"))

    if not args.no_timing:
        ref_path = HERE / "refdata" / "reference.json"
        refdata = json.loads(ref_path.read_text()) if ref_path.exists() else {"shapes": {}}
        ratios = []
        for name, s in SHAPES.items():
            prompts = local_prompts(s["batch"], s["prompt_len"])
            n = s["max_new_tokens"]
            engine.generate(prompts, n, dict(SAMPLING))
            ts = []
            for _ in range(args.reps):
                t = time.perf_counter()
                engine.generate(prompts, n, dict(SAMPLING))
                ts.append(time.perf_counter() - t)
            med = statistics.median(ts)
            seed_s = (refdata.get("shapes", {}).get(name) or {}).get("seed_time_s")
            r = seed_s / med if seed_s else None
            if r:
                ratios.append(r)
            rt = f" -> {r:.3f}x vs seed" if r else ""
            print(f"  {name}: {med*1000:.0f} ms ({med/n*1000:.1f} ms/step, "
                  f"{s['batch']*n/med:.1f} tok/s){rt}")
        if ratios:
            print(f"  local timing geomean {statistics.geometric_mean(ratios):.3f}x (smoke only)")

    if not args.no_acc:
        sc_path = HERE / "refdata" / "acc_selfcheck.json"
        if not sc_path.exists():
            print("no refdata/acc_selfcheck.json; run tools/make_acc_quality_suite.py first")
            return 0
        sc = json.loads(sc_path.read_text())
        items = sc["items"]
        by_fam: dict = {}
        lost = []
        t0 = time.perf_counter()
        for it in items:
            sampling = {"temperature": 0.0, "ignore_eos": bool(it.get("ignore_eos", False))}
            out = engine.generate([it["prompt_ids"]], int(it["max_new_tokens"]), sampling)
            text = tok.decode(out[0])
            ok = grade_item(it, text)
            fam = it["family"]
            by_fam.setdefault(fam, [0, 0])
            by_fam[fam][1] += 1
            by_fam[fam][0] += bool(ok)
            if not ok:
                lost.append(it["id"])
        print(f"\nPUBLIC self-check accuracy ({len(items)} items, {time.perf_counter()-t0:.0f}s):")
        tot_ok = tot_n = 0
        for fam, (ok, n) in sorted(by_fam.items()):
            print(f"  {fam:10s} {ok}/{n}")
            tot_ok += ok
            tot_n += n
        print(f"  overall    {tot_ok}/{tot_n} = {tot_ok/tot_n:.3f}  (stock = 1.000)")
        if lost:
            print(f"  lost {len(lost)}: {', '.join(lost[:12])}")
        print("  (this is a local signal, NOT the graded gate; the gate is private)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
