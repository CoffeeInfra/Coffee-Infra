#!/usr/bin/env python3
"""Extract a champion's infra codebase from a preserved evolution trajectory.

The trajectory's `repo/` is a git repository holding EVERY candidate commit, so
any point in the lineage can be reconstructed exactly -- not just the final best.

    # list the lineage, best first
    python3 extract_champion.py h3_sol/results/round1-qwen4max --list

    # extract the best candidate's overlay into a directory
    python3 extract_champion.py h3_sol/results/round1-qwen4max --best --out /tmp/champ

    # extract a specific commit
    python3 extract_champion.py h3_sol2/results/round2-glm53 --commit 395efa53 --out /tmp/c

    # build a runnable seed: the example's seed tree with the champion overlay in place
    python3 extract_champion.py h3_sol/results/round1-qwen4max --best --seed h3_sol2/seed --out /tmp/newseed

WHAT YOU GET
    <out>/h3spec/overlay/...   the candidate's patched modules, exactly as graded
    <out>/CHAMPION.json        score, per-shape feedback, quality verdict, parent,
                               generation, and the full commit hash

The overlay is a set of files that shadow `vllm_omni.*` / `vllm.*` at import time
via the `h3spec` finder in the seed. To run it, put the overlay inside a seed tree
and point the engine at that tree -- `--seed` does that for you.

NOTE ON `_root_*` MIRRORS
Round-1 agents left a dead `_root_vllm_omni/` mirror in the overlay. It maps to no
real module and is never imported, but it is counted in the overlay fingerprint.
It is stripped by default; pass --keep-mirrors to reproduce the tree byte-for-byte.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args],
                          capture_output=True, text=True, check=True).stdout


def attempts(traj: Path) -> list[dict]:
    out = []
    for f in sorted((traj / "shared" / "attempts").glob("*.json")):
        try:
            d = json.loads(f.read_text())
        except ValueError:
            continue
        d["_file"] = f.name
        out.append(d)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trajectory", type=Path)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--best", action="store_true")
    ap.add_argument("--commit")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--seed", type=Path, help="copy this seed tree and install the overlay into it")
    ap.add_argument("--keep-mirrors", action="store_true")
    a = ap.parse_args()

    traj = a.trajectory.resolve()
    repo = traj / "repo"
    if not repo.is_dir():
        print(f"no git repo at {repo}", file=sys.stderr)
        return 1
    att = attempts(traj)

    if a.list:
        scored = [d for d in att if isinstance(d.get("score"), (int, float))
                  and (d.get("generation", -1) >= 0)]
        scored.sort(key=lambda d: -d["score"])
        print(f"{len(scored)} scored candidates, {git(repo,'rev-list','--all','--count').strip()} commits\n")
        print(f"{'score':>8} {'gen':>4} {'commit':10} title")
        for d in scored:
            print(f"{d['score']:8.4f} {d.get('generation'):>4} "
                  f"{str(d.get('commit_hash'))[:10]:10} {str(d.get('title'))[:64]}")
        return 0

    rec = None
    if a.best:
        scored = [d for d in att if isinstance(d.get("score"), (int, float))
                  and d.get("generation", -1) >= 0]
        if not scored:
            print("no scored candidates", file=sys.stderr); return 1
        # The PROMOTED champion, not the raw highest score. They differ: a
        # candidate can score above the incumbent and still not be promoted
        # (min_gain), and in round 1 that candidate was a cross-request
        # memoisation the contract explicitly refuses. Picking max(score) would
        # hand back exactly that codebase. driver.log carries the authoritative
        # best_commit; fall back to max(score) with a warning when it is absent
        # (a live run has not written its final summary yet).
        commit = None
        dlog = traj / "driver.log"
        if dlog.is_file():
            m = re.findall(r'"best_commit":\s*"([0-9a-f]{40})"', dlog.read_text())
            if m:
                commit = m[-1]
        if commit:
            rec = next((d for d in att if d.get("commit_hash") == commit), None)
            top = max(scored, key=lambda d: d["score"])
            if rec is not None and top["commit_hash"] != commit:
                print(f"NOTE: highest score is {top['commit_hash'][:8]} "
                      f"({top['score']:.4f}) but the driver promoted {commit[:8]} "
                      f"({rec['score']:.4f}). Using the promoted one.")
                print(f"      highest-scoring title: {str(top.get('title'))[:70]}")
        else:
            rec = max(scored, key=lambda d: d["score"])
            commit = rec["commit_hash"]
            print("WARNING: no driver.log best_commit (live run?); "
                  "falling back to the highest score, which may not be the "
                  "promoted champion.", file=sys.stderr)
    elif a.commit:
        commit = git(repo, "rev-parse", a.commit).strip()
        rec = next((d for d in att if str(d.get("commit_hash", "")).startswith(a.commit)), None)
    else:
        ap.error("give --list, --best or --commit")
        return 2

    out = a.out or Path(f"./champion-{commit[:8]}")
    out.mkdir(parents=True, exist_ok=True)

    if a.seed:
        if not a.seed.is_dir():
            print(f"no seed tree at {a.seed}", file=sys.stderr); return 1
        shutil.copytree(a.seed, out, dirs_exist_ok=True)
        ov = out / "h3spec" / "overlay"
        if ov.exists():
            shutil.rmtree(ov)

    with tempfile.NamedTemporaryFile(suffix=".tar", delete=False) as tf:
        tarpath = Path(tf.name)
    try:
        with tarpath.open("wb") as fh:
            subprocess.run(["git", "-C", str(repo), "archive", commit, "h3spec/overlay"],
                           stdout=fh, check=True)
        with tarfile.open(tarpath) as tar:
            tar.extractall(out, filter="data")
    finally:
        tarpath.unlink(missing_ok=True)

    ov = out / "h3spec" / "overlay"
    if not a.keep_mirrors:
        for d in list(ov.glob("_root_*")) + list(ov.glob("_orig_*")):
            shutil.rmtree(d, ignore_errors=True)

    files = sorted(str(p.relative_to(ov)) for p in ov.rglob("*.py"))
    meta = dict(commit=commit, source=str(traj),
                score=(rec or {}).get("score"), generation=(rec or {}).get("generation"),
                title=(rec or {}).get("title"), parent=(rec or {}).get("parent_hash"),
                status=(rec or {}).get("status"),
                quality=((rec or {}).get("metadata") or {}).get("correctness"),
                feedback=(rec or {}).get("feedback"), modules=files)
    (out / "CHAMPION.json").write_text(json.dumps(meta, indent=2))

    print(f"commit {commit}")
    print(f"score  {meta['score']}   gen {meta['generation']}   {meta['status']}")
    print(f"title  {meta['title']}")
    print(f"{len(files)} overlay module(s) -> {ov}")
    for f in files:
        print("   ", f)
    print(f"\nmetadata: {out/'CHAMPION.json'}")
    if a.seed:
        print(f"runnable seed at {out} (overlay installed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
