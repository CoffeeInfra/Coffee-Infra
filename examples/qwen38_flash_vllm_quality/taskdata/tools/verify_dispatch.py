#!/usr/bin/env python3
"""Heavy verifiers, run in the tools interpreter (verify_python, /opt/venv).

Usage: python -I verify_dispatch.py PAYLOAD.json
Reads one JSON payload, writes one JSON verdict line to stdout:
    {"passed": bool, ...detail}

Types:
  math    math_verify on the boxed answer (qbench's grade_math rule: no
          \\boxed in the content -> fail).
  lcb     the vendored LiveCodeBench checker on the last fenced code block,
          against the task's frozen public+private tests.
  pytest  copy the hidden tests into the sandbox and run pytest there.

Stdlib + the tools venv's packages only; never imports the engine.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vendor"))


def verify_math(p: dict) -> dict:
    content = p.get("content") or ""
    if "\\boxed" not in content:
        return {"passed": False, "pred": None, "reason": "no boxed answer"}
    try:
        from math_verify import parse, verify

        gold = parse("$" + p["gold"] + "$")
        pred = parse(content)
        ok = bool(verify(gold, pred))
        return {"passed": ok, "pred": str(pred[-1]) if pred else None}
    except Exception as exc:
        return {"passed": False, "pred": f"ERR {exc!r}"[:120]}


def _code_of(text: str) -> str:
    """Official LCB extraction: the last fenced block."""
    lines = text.split("\n")
    idx = [i for i, x in enumerate(lines) if "```" in x]
    return "\n".join(lines[idx[-2] + 1: idx[-1]]) if len(idx) >= 2 else ""


def verify_lcb(p: dict) -> dict:
    code = _code_of(p.get("content") or "")
    if not code.strip():
        return {"passed": False, "reason": "no code block"}
    try:
        from lcb_runner.evaluation.compute_code_generation_metrics import check_correctness

        sample = {"input_output": json.dumps(p["tests"])}
        cwd = os.getcwd()
        sandbox = Path("/tmp/q38q_lcb_sandbox")
        sandbox.mkdir(exist_ok=True)
        os.chdir(sandbox)
        try:
            res, meta = check_correctness(sample, code, timeout=int(p.get("timeout", 6)),
                                          debug=False)
        finally:
            os.chdir(cwd)
        ok = bool(res) and all((x is True) or (x == 1 and not isinstance(x, bool)) for x in res)
        return {"passed": ok, "n_tests": len(res),
                "detail": "pass" if ok else str(meta)[:200]}
    except Exception as exc:
        return {"passed": False, "reason": f"{type(exc).__name__}: {exc}"[:200]}


def verify_pytest(p: dict) -> dict:
    sandbox = Path(p["sandbox"])
    tests_src = Path(p["tests_src"])
    if not tests_src.exists():
        return {"passed": False, "reason": f"tests missing: {tests_src}"}
    dst = sandbox / "_tests"
    if dst.exists():
        shutil.rmtree(dst)
    if tests_src.is_dir():
        shutil.copytree(tests_src, dst)
    else:
        dst.mkdir()
        shutil.copy2(tests_src, dst / tests_src.name)
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # The same PATH the model's shell had (/opt/venv/bin first), so the tests
    # subprocess the same capable interpreter the model used.
    env["PATH"] = "/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    env["HOME"] = str(sandbox)
    try:
        for cmd in p.get("pre") or []:
            r = subprocess.run(["bash", "-c", cmd], cwd=str(sandbox), env=env,
                               capture_output=True, text=True, timeout=120)
            if r.returncode != 0:
                return {"passed": False, "reason": f"pre step failed: {cmd}: {r.stderr[-400:]}"}
        r = subprocess.run(
            [sys.executable, "-m", "pytest", str(dst), "-x", "-q", "--no-header", "-p", "no:cacheprovider"],
            cwd=str(sandbox), capture_output=True, text=True,
            timeout=int(p.get("timeout", 300)), env=env)
        out = (r.stdout or "")[-3000:] + (r.stderr or "")[-1000:]
        return {"passed": r.returncode == 0, "rc": r.returncode, "output": out}
    except subprocess.TimeoutExpired:
        return {"passed": False, "reason": "pytest timed out"}


def main() -> int:
    p = json.loads(Path(sys.argv[1]).read_text())
    fn = {"math": verify_math, "lcb": verify_lcb, "pytest": verify_pytest}.get(p["type"])
    if fn is None:
        print(json.dumps({"passed": False, "reason": f"unknown type {p['type']}"}))
        return 0
    try:
        verdict = fn(p)
    except Exception as exc:
        verdict = {"passed": False, "reason": f"{type(exc).__name__}: {exc}"[:300]}
    print(json.dumps(verdict, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
