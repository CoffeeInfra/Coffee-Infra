"""Execution-based grading for the tier-3 accuracy gate.

The math family is graded by answer extraction (quality.py). The other five
families are graded by what the answer *does*:

  coding / swe   write the generated function beside a frozen test harness,
                 run it, pass iff the tests pass.
  terminal       pre-populate a scratch directory with fixture files, run the
                 generated bash, then run a frozen check script on the result.
  agent          parse the generated tool call and compare it structurally to
                 the expected call (name + arguments), BFCL-style.
  jobbench       check the deliverable against objective rubric items
                 (contains / regex / numeric), no LLM judge.

SAFETY. Model-generated code is untrusted. There is no user namespace available
on this box (unshare is exhausted), so isolation is: a fresh scratch directory
per item, a minimal environment (PATH only), a hard wall-clock timeout, and --
when the grader runs as root -- a drop to the unprivileged ``nobody`` uid for the
child, so generated code cannot read the grader's files or the answer key. This
is weaker than a container sandbox; it is adequate for a 0.5B model's short
completions and is documented as a limitation in ENV.md. Nothing here touches
the network by design (tasks are self-contained).
"""
from __future__ import annotations

import json
import os
import pwd
import re
import subprocess
import tempfile
from pathlib import Path

DEFAULT_TIMEOUT = 20.0


def _nobody():
    try:
        return pwd.getpwnam("nobody")
    except KeyError:
        return None


def _demote():
    """preexec_fn: drop to nobody when running as root, into a fresh session."""
    os.setsid()
    if os.geteuid() == 0:
        nb = _nobody()
        if nb is not None:
            os.setgid(nb.pw_gid)
            os.setuid(nb.pw_uid)


def _run(argv: list[str], cwd: Path, timeout: float) -> tuple[int, str, str]:
    env = {"PATH": "/usr/bin:/bin", "HOME": str(cwd), "LANG": "C.UTF-8",
           "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        p = subprocess.run(argv, cwd=str(cwd), env=env, timeout=timeout,
                           capture_output=True, text=True, preexec_fn=_demote)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return 124, "", "timeout"
    except Exception as exc:  # noqa: BLE001
        return 125, "", f"{type(exc).__name__}: {exc}"


def _scratch() -> Path:
    d = Path(tempfile.mkdtemp(prefix="qcl_grade_"))
    d.chmod(0o777)
    return d


def _write(d: Path, name: str, content: str) -> Path:
    p = d / name
    p.write_text(content, encoding="utf-8")
    p.chmod(0o666)
    return p


# --------------------------------------------------------------------------
# coding / swe: run the generated code against frozen tests
# --------------------------------------------------------------------------


def grade_code(answer: str, grade: dict, timeout: float = DEFAULT_TIMEOUT) -> tuple[bool, str]:
    """``grade`` = {"entry": str, "tests": str, "setup": str?, "lang": "python"}.

    The generated code is written to ``solution.py``; ``tests`` is a frozen
    harness that imports/execs it and asserts correctness. Pass iff the harness
    exits 0. ``entry`` names the function the completion was asked to produce
    (used only for diagnostics). For a completion-style prompt the answer is the
    function body or the whole function; the harness is written to accept either
    by exec'ing the solution into its own namespace.
    """
    code = grade.get("prefix", "") + answer
    d = _scratch()
    try:
        _write(d, "solution.py", code)
        harness = grade.get("setup", "") + "\n" + (
            "import importlib.util, sys, traceback\n"
            "spec = importlib.util.spec_from_file_location('solution', 'solution.py')\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "try:\n"
            "    spec.loader.exec_module(mod)\n"
            "except Exception:\n"
            "    traceback.print_exc(); sys.exit(1)\n"
            "globals().update({k: getattr(mod, k) for k in dir(mod) if not k.startswith('__')})\n"
        ) + "\n" + grade["tests"]
        _write(d, "harness.py", harness)
        rc, out, err = _run(["/usr/bin/python3", "-I", "harness.py"], d, timeout)
        return rc == 0, (err or out)[-800:]
    finally:
        _cleanup(d)


def grade_patch(answer: str, grade: dict, timeout: float = DEFAULT_TIMEOUT) -> tuple[bool, str]:
    """SWE / QuixBugs: the answer is a corrected function (or file). Same exec
    harness as coding; ``grade`` may carry ``prefix``/``suffix`` to wrap a body."""
    code = answer
    if grade.get("prefix") or grade.get("suffix"):
        code = grade.get("prefix", "") + answer + grade.get("suffix", "")
    g = {**grade, "tests": grade["tests"]}
    return grade_code(code, g, timeout)


# --------------------------------------------------------------------------
# terminal: run the generated bash on fixtures, then check the result
# --------------------------------------------------------------------------


def grade_bash(answer: str, grade: dict, timeout: float = DEFAULT_TIMEOUT) -> tuple[bool, str]:
    """``grade`` = {"fixtures": {name: content}, "checks": str, "check_lang": "python"|"bash"}.

    Fixtures are written into the scratch dir, the generated command runs there,
    then the frozen check script verifies the post-state. Pass iff checks exit 0.
    """
    d = _scratch()
    try:
        for name, content in (grade.get("fixtures") or {}).items():
            p = _write(d, name, content)
            p.parent.mkdir(parents=True, exist_ok=True)
        cmd = answer.strip()
        _write(d, "task.sh", cmd + "\n")
        rc, out, err = _run(["/bin/bash", "task.sh"], d, timeout)
        if rc != 0:
            return False, f"command exited {rc}: {(err or out)[-400:]}"
        checks = grade["checks"]
        if grade.get("check_lang", "python") == "bash":
            _write(d, "check.sh", checks + "\n")
            rc2, out2, err2 = _run(["/bin/bash", "check.sh"], d, timeout)
        else:
            _write(d, "check.py", checks)
            rc2, out2, err2 = _run(["/usr/bin/python3", "-I", "check.py"], d, timeout)
        return rc2 == 0, (err2 or out2 or err or out)[-800:]
    finally:
        _cleanup(d)


# --------------------------------------------------------------------------
# agent: structural match of a single tool call
# --------------------------------------------------------------------------


def _parse_call(text: str):
    """Extract a {"name": ..., "arguments": {...}} call from a generation.

    Accepts a bare JSON object, a fenced ```json block, or a python-style
    ``name(arg=value)`` call. Returns (name, args_dict) or None.
    """
    from . import quality as Q
    body = Q.extract_code(text).strip()
    # bare or fenced JSON: parse the FIRST complete object (raw_decode), not a
    # greedy brace match -- a base model may ramble past the answer and a greedy
    # \{.*\} would swallow the tail into one invalid blob.
    dec = json.JSONDecoder()
    for cand in (body, text):
        start = cand.find("{")
        if start == -1:
            continue
        try:
            obj, _ = dec.raw_decode(cand[start:])
        except Exception:
            continue
        if isinstance(obj, dict):
            name = obj.get("name") or obj.get("function") or obj.get("tool")
            args = obj.get("arguments") or obj.get("parameters") or obj.get("args") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            if name:
                return str(name), dict(args) if isinstance(args, dict) else {}
    # python-style call: name(k=v, ...)
    m = re.search(r"([A-Za-z_][\w.]*)\s*\((.*)\)", text, re.DOTALL)
    if m:
        name, argstr = m.group(1), m.group(2)
        args = {}
        try:
            import ast
            node = ast.parse(f"f({argstr})", mode="eval").body
            for kw in node.keywords:
                args[kw.arg] = ast.literal_eval(kw.value)
        except Exception:
            pass
        return name, args
    return None


def _args_match(pred: dict, want: dict) -> bool:
    """Every expected argument present and equal (string-normalised). Extra
    predicted arguments are tolerated only if the expected ones all match."""
    for k, v in want.items():
        if k not in pred:
            return False
        pv = pred[k]
        if isinstance(v, str) and isinstance(pv, str):
            if v.strip().lower() != pv.strip().lower():
                return False
        elif pv != v:
            try:
                if float(pv) != float(v):
                    return False
            except (TypeError, ValueError):
                return False
    return True


def grade_toolcall(answer: str, grade: dict) -> tuple[bool, str]:
    """``grade`` = {"name": str, "arguments": dict}. BFCL-style single call."""
    parsed = _parse_call(answer)
    if parsed is None:
        return False, "no parseable tool call"
    name, args = parsed
    want_name = grade["name"]
    if name.split(".")[-1] != want_name.split(".")[-1]:
        return False, f"called {name!r}, expected {want_name!r}"
    if not _args_match(args, grade.get("arguments") or {}):
        return False, f"arguments {args} != expected {grade.get('arguments')}"
    return True, "ok"


# --------------------------------------------------------------------------
# jobbench: objective rubric checks (no LLM judge)
# --------------------------------------------------------------------------


def grade_rubric(answer: str, grade: dict) -> tuple[bool, str]:
    """``grade`` = {"checks": [{"type": contains|regex|number|json_field, ...}],
    "min_pass": int?}. Each check is objective; pass iff >= min_pass satisfied
    (default: all)."""
    from . import quality as Q
    checks = grade.get("checks") or []
    passed = 0
    detail = []
    for c in checks:
        t = c.get("type")
        ok = False
        if t == "contains":
            ok = c["value"].lower() in answer.lower()
        elif t == "regex":
            ok = re.search(c["value"], answer, re.IGNORECASE | re.DOTALL) is not None
        elif t == "number":
            pred = Q.extract_number(answer)
            ok = Q.numbers_equal(pred, str(c["value"]))
        elif t == "json_field":
            try:
                obj = json.loads(Q.extract_code(answer))
                ok = obj.get(c["field"]) == c["value"]
            except Exception:
                ok = False
        elif t == "normalised_contains":
            ok = Q.normalise_text(c["value"]) in Q.normalise_text(answer)
        passed += bool(ok)
        detail.append(f"{t}:{'ok' if ok else 'MISS'}")
    need = grade.get("min_pass", len(checks))
    return passed >= need, f"{passed}/{len(checks)} [{', '.join(detail)}]"


def _cleanup(d: Path) -> None:
    import shutil
    shutil.rmtree(d, ignore_errors=True)


#: kind -> grader. The worker generates; the coordinator grades with these.
def grade_item(item: dict, answer_text: str) -> tuple[bool, str]:
    kind = item["kind"]
    g = item.get("grade") or {}
    if kind == "gen_math":
        from . import quality as Q
        _, ok = Q.grade_gen_math(answer_text, item["gold"], item.get("stops"))
        return ok, ""
    if kind == "gen_code":
        return grade_code(answer_text, g)
    if kind == "gen_patch":
        return grade_patch(answer_text, g)
    if kind == "gen_bash":
        return grade_bash(answer_text, g)
    if kind == "gen_toolcall":
        return grade_toolcall(answer_text, g)
    if kind == "gen_rubric":
        return grade_rubric(answer_text, g)
    raise ValueError(f"no execution grader for kind {kind!r}")
