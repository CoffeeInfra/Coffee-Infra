"""Verification dispatch: one frozen verifier per task, deterministic.

The grader venv is stdlib-only. Verifiers that need third-party libraries
(math_verify for competition math, the vendored LiveCodeBench checker for
coding, pytest for sandbox tests) run in a separate interpreter
(``verify_python``, the host's /opt/venv) through ``tools/verify_dispatch.py``;
everything else (state predicates, fact checks, exact answers) is checked here.

A verifier returns ``(passed: bool, detail: dict)``. Nothing here is produced
by the model: gold answers, test cases and predicates are frozen into the task
at build time, after the stock engine was screened on them.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

from .agent_env import check_state


def _norm(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"[\s,]+", " ", s)
    return s.strip(" .;$")


def _run_tools(verify_python: str, dispatch: Path, payload: dict,
               timeout: float) -> dict:
    """Run one heavy verifier in the tools interpreter; read its JSON verdict."""
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(payload, f)
        pf = f.name
    try:
        r = subprocess.run([verify_python, "-I", str(dispatch), pf],
                           capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            return {"passed": False, "error": f"verifier rc={r.returncode}: {r.stderr[-600:]}"}
        return json.loads(r.stdout.strip().splitlines()[-1])
    except subprocess.TimeoutExpired:
        return {"passed": False, "error": f"verifier timed out after {timeout:.0f}s"}
    except Exception as exc:
        return {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        Path(pf).unlink(missing_ok=True)


def verify_task(task: dict, answer: str, env, finish: str | None, *,
                verify_python: str, dispatch: Path, tools_timeout: float = 600.0) -> tuple[bool, dict]:
    v = task["verify"]
    t = v["type"]

    if t == "math":
        # qbench's rule: a response that never left the thinking phase fails.
        if finish == "length" or not (answer or "").strip():
            return False, {"reason": "truncated or empty answer"}
        res = _run_tools(verify_python, dispatch,
                         {"type": "math", "gold": v["gold"], "content": answer},
                         tools_timeout)
        return bool(res.get("passed")), res

    if t == "lcb":
        if finish == "length" or not (answer or "").strip():
            return False, {"reason": "truncated or empty answer"}
        res = _run_tools(verify_python, dispatch,
                         {"type": "lcb", "tests": v["tests"], "content": answer,
                          "timeout": int(v.get("timeout", 6))},
                         tools_timeout)
        return bool(res.get("passed")), res

    if t == "pytest":
        # Hidden tests: copied into the sandbox only now, after the model is
        # done (SWE-bench / terminal-bench methodology). ``pre`` runs first
        # (e.g. copying a test driver the tests invoke into the working dir).
        sandbox = Path(env.root)
        tests_src = Path(task["_dir"]) / v["tests"]
        res = _run_tools(verify_python, dispatch,
                         {"type": "pytest", "sandbox": str(sandbox),
                          "tests_src": str(tests_src),
                          "pre": v.get("pre") or [],
                          "timeout": int(v.get("timeout", 300))},
                         tools_timeout + 120)
        return bool(res.get("passed")), res

    if t == "state":
        ok, results = check_state(env.state(), v["checks"])
        sub = v.get("submitted")
        if sub is not None:
            got = env.state().get("submitted")
            mode = sub.get("mode", "exact")
            want = str(sub.get("value", ""))
            if mode == "exact":
                ok = ok and got is not None and _norm(got) == _norm(want)
            elif mode == "contains":
                ok = ok and got is not None and _norm(want) in _norm(got)
            elif mode == "numeric":
                try:
                    ok = ok and got is not None and abs(
                        float(re.sub(r"[^\d.eE+-]", "", got)) - float(want)) <= float(sub.get("tol", 1e-6))
                except Exception:
                    ok = False
        return ok, {"checks": results, "submitted": env.state().get("submitted")}

    if t == "facts":
        results = []
        ok = True
        for c in v["checks"]:
            target = c.get("target", "answer")
            if target == "answer":
                text = answer or ""
            elif target == "file":
                p = Path(env.root) / c["path"]
                text = p.read_text(encoding="utf-8", errors="replace") if p.is_file() else ""
            else:
                text = ""
            op = c.get("op", "contains")
            val = c.get("value", "")
            try:
                if op == "contains":
                    good = _norm(val) in _norm(text)
                elif op == "contains_raw":
                    good = str(val) in text
                elif op == "regex":
                    good = re.search(val, text, re.S | re.I) is not None
                elif op == "not_contains":
                    good = _norm(val) not in _norm(text)
                elif op == "numeric":
                    nums = [float(x.replace(",", "")) for x in
                            re.findall(r"-?\d[\d,]*\.?\d*", text)]
                    good = any(abs(n - float(val)) <= float(c.get("tol", 0.01)) for n in nums)
                else:
                    good = False
            except Exception:
                good = False
            ok = ok and good
            results.append({"desc": c.get("desc", f"{target}:{op}:{str(val)[:60]}"),
                            "passed": good})
        return ok, {"checks": results}

    if t == "exact":
        if finish == "length":
            return False, {"reason": "truncated answer"}
        mode = v.get("mode", "exact")
        want = str(v.get("value", ""))
        if mode == "numeric":
            try:
                got = float(re.sub(r"[^\d.eE+-]", "", answer or ""))
                ok = abs(got - float(want)) <= float(v.get("tol", 1e-6))
            except Exception:
                ok = False
        else:
            ok = _norm(answer) == _norm(want)
        return ok, {"want": want, "got": (answer or "")[:200]}

    return False, {"error": f"unknown verifier type {t!r}"}
