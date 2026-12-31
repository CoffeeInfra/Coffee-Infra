"""Merge one freshly-built scenario into an already-frozen reference.

WHY THIS EXISTS
    make_refdata.py writes reference.json with `write_text(ref_payload(...))`
    -- a WHOLE-FILE overwrite built from the scenarios it was given. So
    `--only <new shape>` run against the real taskdata would replace the file
    with a one-shape reference and silently destroy the other sixteen. The
    frozen answers are the task's ground truth; rebuilding all of them to add
    one shape costs ~7 h of GPU instead of ~3 h.

    The safe path is: build the new shape into an ISOLATED directory that
    reuses the existing passages byte for byte (task_addshape.yaml points
    taskdata_dir / public_refdata_dir at taskdata_new / seed/refdata_new), then
    merge that one scenario's entries and regret calibration into the frozen
    file. This script does the merge.

    Merging is valid because a reference entry is self-contained: its offsets
    index the shared passages, and its stock ids / columns / timings were
    measured on those offsets. The shared rng means an isolated build draws
    different windows than a full rebuild would have -- that is fine, any
    window is a legal prompt, and the answers are frozen for the windows it
    actually drew. Nothing about the other shapes depends on the draw order.

WHAT IT CHECKS BEFORE WRITING
    * engine config, engine_build, model_dir, vllm/torch versions and the
      gate budget must be IDENTICAL on both sides -- a reference frozen under
      a different engine config is not a reference for this task.
    * the shape must be absent from the destination (use --replace to
      overwrite an existing one deliberately).
    * every merged entry must be a witness with screen_argmax == 1.0, because
      this task gates on exact teacher-forced argmax identity: a row stock
      cannot reproduce would make the gate unpassable.

USAGE
    python3 merge_refdata.py --shape ctx240_gen16k \
        --from taskdata_new --into taskdata
    python3 merge_refdata.py --shape ctx240_gen16k \
        --from seed/refdata_new --into seed/refdata
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Top-level keys that must agree for two references to describe the same task.
MUST_MATCH = ("engine", "engine_build", "model_dir", "vllm_version", "torch_version",
              "budget", "stock_precision_flags")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shape", required=True)
    ap.add_argument("--from", dest="src", required=True)
    ap.add_argument("--into", dest="dst", required=True)
    ap.add_argument("--replace", action="store_true",
                    help="allow overwriting an existing scenario of this name")
    ap.add_argument("--allow-nonwitness", action="store_true",
                    help="permit entries stock could not reproduce (NOT for this task)")
    a = ap.parse_args()

    src = (HERE / a.src / "reference.json").resolve()
    dst = (HERE / a.dst / "reference.json").resolve()
    new = json.loads(src.read_text())
    old = json.loads(dst.read_text())

    for k in MUST_MATCH:
        if json.dumps(new.get(k), sort_keys=True) != json.dumps(old.get(k), sort_keys=True):
            print(f"REFUSE: {k} differs between the two references.\n"
                  f"  from: {json.dumps(new.get(k), sort_keys=True)[:300]}\n"
                  f"  into: {json.dumps(old.get(k), sort_keys=True)[:300]}")
            return 1

    if a.shape not in (new.get("entries") or {}):
        print(f"REFUSE: {a.shape} is not in {src}")
        return 1
    if a.shape in (old.get("entries") or {}) and not a.replace:
        print(f"REFUSE: {a.shape} already frozen in {dst}; pass --replace to overwrite")
        return 1

    entries = new["entries"][a.shape]
    cal = (new.get("regret_calibration") or {}).get(a.shape)
    if cal is None:
        print(f"REFUSE: no regret_calibration for {a.shape} in {src}")
        return 1

    # This task's gate is exact teacher-forced argmax identity, so every row
    # must be one stock reproduces. Check before writing, not after.
    bad = []
    for i, p in enumerate(entries):
        if not all(p.get("witness") or []):
            bad.append((i, "not a witness", p.get("witness_why")))
        sa = p.get("screen_argmax") or []
        if sa and min(sa) < 1.0:
            bad.append((i, "screen_argmax < 1.0", min(sa)))
        if not p.get("teach_top1"):
            bad.append((i, "no forced argmax column", None))
    if bad and not a.allow_nonwitness:
        print(f"REFUSE: {a.shape} has rows stock does not reproduce exactly:")
        for row in bad:
            print("   ", row)
        return 1

    backup = dst.with_suffix(f".json.bak-{time.strftime('%Y%m%d-%H%M%S')}")
    shutil.copy2(dst, backup)

    old.setdefault("entries", {})[a.shape] = entries
    old.setdefault("regret_calibration", {})[a.shape] = cal
    # Keep the destination's provenance: its built_at is when the bulk was
    # frozen. Record the merge so the file says what happened to it.
    old.setdefault("merged_shapes", []).append(
        {"shape": a.shape, "from": str(src), "at": time.time(),
         "entries": len(entries), "backup": backup.name})
    dst.write_text(json.dumps(old, indent=1), encoding="utf-8")

    print(f"merged {a.shape}: {len(entries)} entries into {dst}")
    print(f"  backup: {backup.name}")
    print(f"  scenarios now: {len(old['entries'])}")
    print(f"  regret_calibration[{a.shape}] = {json.dumps(cal)}")
    n = sum(len(p['teach_top1'][0]) for p in entries)
    print(f"  forced positions: {n} over {len(entries)} entries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
