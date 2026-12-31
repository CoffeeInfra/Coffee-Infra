#!/usr/bin/env python3
"""Build-time proof for `agent` (db) tasks: the initial state fails the
verifier, and the reference solver (solution/solve.py::solve(env)) reaches a
state that passes. No engine. Run from the example dir:

    /opt/venv/bin/python -I tools/prove_agent.py taskpool/agent/<name>
"""
import importlib.util
import json
import sys
from pathlib import Path

EX = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EX / "grader" / "src"))
from qwen38_quality_grader.bench.agent_env import DbEnv  # noqa: E402
from qwen38_quality_grader.bench.verify import verify_task  # noqa: E402


def main() -> int:
    td = Path(sys.argv[1]).resolve()
    task = json.loads((td / "task.json").read_text())
    task["_dir"] = str(td)
    spec = task["env"]["spec"]

    env0 = DbEnv(spec)
    ok0, d0 = verify_task(task, "", env0, "stop",
                          verify_python="/opt/venv/bin/python",
                          dispatch=EX / "tools" / "verify_dispatch.py")
    print(f"initial state: passed={ok0} (want False)")

    sol = td / "solution" / "solve.py"
    spec_mod = importlib.util.spec_from_file_location("solve", sol)
    mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(mod)
    env1 = DbEnv(spec)
    mod.solve(env1)
    ok1, d1 = verify_task(task, "", env1, "stop",
                          verify_python="/opt/venv/bin/python",
                          dispatch=EX / "tools" / "verify_dispatch.py")
    print(f"reference solver: passed={ok1} (want True); submitted={env1.submitted!r}")
    if not ok1:
        print(" ", json.dumps(d1, indent=1)[:1500])
    return 0 if (ok1 and not ok0) else 1


if __name__ == "__main__":
    sys.exit(main())
