#!/usr/bin/env python3
"""Build-time task proof: the reference solution passes the verifier, and the
untouched starting state fails it. Run from the example dir:

    /opt/venv/bin/python tools/prove_task.py taskpool/terminal/cancel-async-tasks

This is how every adapted terminal-bench / authored swe task is qualified
before it enters the screening pool. It does NOT run the engine.
"""
import json
import subprocess
import sys
from pathlib import Path

EX = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EX / "grader" / "src"))

from qwen38_quality_grader.bench.sandbox import SandboxEnv  # noqa: E402
from qwen38_quality_grader.bench.verify import verify_task  # noqa: E402

VERIFY_PY = "/opt/venv/bin/python"
DISPATCH = EX / "tools" / "verify_dispatch.py"


def main() -> int:
    task_dir = Path(sys.argv[1]).resolve()
    task = json.loads((task_dir / "task.json").read_text())
    task["_dir"] = str(task_dir)
    root = Path("/tmp/q38q_sandbox")
    root.mkdir(exist_ok=True)

    # 1. untouched state must FAIL (the tests have something to catch)
    env = SandboxEnv(task_dir, root, task.get("env"))
    assert not env.setup_error, env.setup_error
    ok_empty, detail = verify_task(task, "", env, "stop",
                                   verify_python=VERIFY_PY, dispatch=DISPATCH)
    env.cleanup()
    print(f"untouched state: passed={ok_empty} (want False)")
    if ok_empty:
        print("  FAIL: verifier passes the empty state -- tests are vacuous")
        print(" ", str(detail)[:500])

    # 2. reference solution must PASS
    sol = task_dir / "solution" / "solve.sh"
    if not sol.is_file():
        print("no solution/solve.sh -- cannot prove; author one")
        return 2
    env = SandboxEnv(task_dir, root, task.get("env"))
    r = subprocess.run(["bash", str(sol)], cwd=str(env.root), capture_output=True,
                       text=True, timeout=600)
    if r.returncode != 0:
        print(f"solution rc={r.returncode}: {r.stderr[-800:]}")
        env.cleanup()
        return 3
    ok_sol, detail = verify_task(task, "", env, "stop",
                                 verify_python=VERIFY_PY, dispatch=DISPATCH)
    env.cleanup()
    print(f"reference solution: passed={ok_sol} (want True)")
    if not ok_sol:
        print(" ", str(detail)[:1200])
    return 0 if (ok_sol and not ok_empty) else 1


if __name__ == "__main__":
    sys.exit(main())
