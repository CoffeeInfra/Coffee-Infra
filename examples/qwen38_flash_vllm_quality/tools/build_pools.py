#!/usr/bin/env python3
"""Build the math + coding candidate pools from the qbench datasets.

math: AIME 2025/2026 + HMMT Feb/Nov 2025 (real competition problems, gold
answers graded by math_verify). coding: LiveCodeBench v6 hard questions, graded
by the vendored official checker against the frozen public+private tests.

Only the first sample (s0) of each question is taken -- the gate is pass@1 on a
fixed seed, and screening repeats decide robustness. Writes task dirs under
taskpool/math and taskpool/coding. Run from the example dir:

    /opt/venv/bin/python -I tools/build_pools.py [--math-per-bench N] [--coding-hard N]
"""
import argparse
import base64
import json
import pickle
import sys
import zlib
from pathlib import Path

QB = Path("/mnt/workspace/user/qbench")
EX = Path(__file__).resolve().parents[1]


def write_task(cat, name, task):
    d = EX / "taskpool" / cat / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "task.json").write_text(json.dumps(task, indent=1, ensure_ascii=False))


def build_math(per_bench: int):
    benches = ["aime_2025", "aime_2026", "hmmt_feb_2025", "hmmt_nov_2025"]
    n = 0
    for b in benches:
        items = [json.loads(l) for l in open(QB / "data" / f"{b}.jsonl")]
        s0 = [it for it in items if it["id"].endswith("/s0")]
        for it in s0[:per_bench]:
            qid = it["qid"]
            name = f"{b}_{qid}"
            task = {
                "id": f"math/{name}", "category": "math", "kind": "single",
                "messages": it["messages"], "profile": "general",
                "max_tokens": 32768, "max_turns": 1,
                "verify": {"type": "math", "gold": it["gold"]},
                "meta": {"source": b, "qid": qid},
            }
            write_task("math", name, task)
            n += 1
    print(f"math: {n} tasks")


def _lcb_tests():
    raw = {}
    for l in open(QB / "data_raw/livecodebench__code_generation_lite/test6.jsonl"):
        r = json.loads(l)
        try:
            priv = json.loads(r["private_test_cases"])
        except Exception:
            priv = json.loads(pickle.loads(zlib.decompress(base64.b64decode(r["private_test_cases"].encode()))))
        tests = json.loads(r["public_test_cases"]) + priv
        raw[r["question_id"]] = {
            "inputs": [t["input"] for t in tests],
            "outputs": [t["output"] for t in tests],
            "fn_name": json.loads(r["metadata"]).get("func_name"),
        }
    return raw


def build_coding(n_hard: int):
    tests = _lcb_tests()
    items = [json.loads(l) for l in open(QB / "data" / "lcb_v6.jsonl")]
    hard = [it for it in items if it.get("difficulty") == "hard" and it["id"].endswith("/s0")]
    n = 0
    for it in hard[:n_hard]:
        qid = it["qid"]
        if qid not in tests:
            continue
        name = f"lcb_{qid}"
        task = {
            "id": f"coding/{name}", "category": "coding", "kind": "single",
            "messages": it["messages"], "profile": "coding",
            "max_tokens": 32768, "max_turns": 1,
            "verify": {"type": "lcb", "tests": tests[qid], "timeout": 6},
            "meta": {"source": "lcb_v6", "qid": qid, "difficulty": "hard",
                     "platform": it.get("platform")},
        }
        write_task("coding", name, task)
        n += 1
    print(f"coding: {n} hard tasks")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--math-per-bench", type=int, default=20)
    ap.add_argument("--coding-hard", type=int, default=50)
    a = ap.parse_args()
    build_math(a.math_per_bench)
    build_coding(a.coding_hard)


if __name__ == "__main__":
    main()
