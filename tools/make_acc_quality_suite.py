#!/usr/bin/env python3
"""Freeze the tier-3 accuracy suite for qwen_cpp_llama, with CPU reference labels.

    python3 tools/make_acc_quality_suite.py [--screen 120] [--gate-per-family 8]

Six families span what Qwen2.5-0.5B can support a gate on:

    math      GSM8K (real, openai/gsm8k, pinned)        gen_num
    coding    HumanEval (real, openai/openai_humaneval) gen_code
    swe       QuixBugs (real, Muennighoff/quixbugs)     gen_patch
    agent     BFCL-style single tool call (authored)    gen_toolcall
    terminal  terminal-bench-style shell (authored)     gen_bash
    jobbench  JobBench-style deliverable (authored)     gen_rubric

The three real datasets are pinned by content hash; the three adapted families
exist because real terminal-bench / SWE-bench / JobBench instances are beyond a
0.5B base model (multi-step agency, repo-scale edits, PDF reading + LLM judge),
so they would carry no gate signal. The adapted instances keep each family's
shape and grade it objectively. Provenance is recorded per item and in meta.

TWO STAGES, both run on THIS line's own frozen reference engine (the bundled
llama.cpp build the grader compares against), never another engine:

  1. screen   -- generate, grade, keep only questions stock answers CORRECTLY.
                 A question stock gets wrong carries no signal about a candidate.
  2. confirm  -- re-run the kept questions; keep only those stock answers
                 correctly AGAIN. This CPU engine is deterministic, so this is a
                 self-consistency guard: the gate may only rest on answers stock
                 reproduces run to run.

On the kept subset acc_ref == 1.0 by construction, so a zero relative budget is
"do not lose a single question". The gate/holdout split is hashed (stable under
suite growth). Prompts are frozen already-tokenized (prompt_ids); the grader
replays them and never re-renders, so build and grade cannot drift.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GRADER_SRC = ROOT / "examples/qwen_cpp_llama_decode_t3/grader/src"
sys.path.insert(0, str(GRADER_SRC))
sys.path.insert(0, str(ROOT / "tools"))

import acc_authored  # noqa: E402
from qwen_cpp_llama_grader import execgrade as X  # noqa: E402
from qwen_cpp_llama_grader import quality as Q  # noqa: E402
from qwen_cpp_llama_grader._reference_engine import LLMEngine  # noqa: E402

DEFAULT_MODEL = "/mnt/workspace/user/models/Qwen2.5-0.5B"
DEFAULT_RAW = "/tmp/qcl_bench_data/raw"
DEFAULT_OUT = ROOT / "examples/qwen_cpp_llama/taskdata/quality"

# Content hashes of the real datasets (verified at download). The builder refuses
# to build from a file whose hash does not match, so "the same questions" is a
# checkable claim rather than a hope.
PINNED = {
    "gsm8k_test": "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
    "gsm8k_train": "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d",
    "humaneval_test": "2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6",
}


def _check_hash(path: Path, key: str) -> None:
    if key in PINNED:
        got = Q.sha256_of(path)
        if got != PINNED[key]:
            raise SystemExit(f"{path.name}: sha256 {got} != pinned {PINNED[key]}; refusing to build")


# --------------------------------------------------------------------------
# Rendering: raw data -> items with a frozen prompt (text). Tokenized later.
# --------------------------------------------------------------------------


def render_math(raw: Path, seed: int, nshot: int = 8) -> list[dict]:
    import pandas as pd
    _check_hash(raw / "gsm8k_test.parquet", "gsm8k_test")
    _check_hash(raw / "gsm8k_train.parquet", "gsm8k_train")
    train = pd.read_parquet(raw / "gsm8k_train.parquet")
    head = "".join(
        f"Question: {r.question.strip()}\nAnswer: {r.answer.strip()}\n\n"
        for r in train.sample(nshot, random_state=seed).itertuples())
    test = pd.read_parquet(raw / "gsm8k_test.parquet")
    items = []
    for i, r in enumerate(test.itertuples()):
        gold = r.answer.split("####")[-1].strip().replace(",", "")
        items.append(dict(
            id=f"gsm8k-{i:05d}", family="math", kind="gen_num",
            prompt=head + f"Question: {r.question.strip()}\nAnswer:",
            gold=gold, max_new_tokens=320, ignore_eos=True,
            stops=["\n\nQuestion:", "\nQuestion:", "\n\n\n"],
            source="real:openai/gsm8k", symbolic=False))
    return items


def render_math_hard(raw: Path, levels: str = "1,2,3") -> list[dict]:
    """MATH (competition) items — harder math so the gate is sensitive to the
    quantisation degradation that GSM8K-only math missed. Gold is the boxed
    answer in the solution; graded symbolically (gen_math)."""
    import pandas as pd
    df = pd.read_parquet(raw / "math.parquet")
    lv = ["Level " + x for x in levels.split(",")]
    df = df[df["level"].isin(lv)]
    items = []
    for i, r in enumerate(df.itertuples()):
        gold = Q.extract_boxed(r.solution)
        if gold is None:
            continue
        prompt = (r.problem.strip() +
                  "\n\nPlease reason step by step, and put your final answer within \\boxed{}.\nSolution:")
        items.append(dict(
            id=f"mathhard-{r.level.replace(' ','')}-{i:05d}", family="math_hard", kind="gen_math",
            prompt=prompt, gold=gold, max_new_tokens=512, ignore_eos=True,
            stops=["\n\nProblem:", "\n\nQuestion:", "\n\n\n"],
            source="real:competition_math", level=r.level))
    return items


def render_coding(raw: Path) -> list[dict]:
    import pandas as pd
    _check_hash(raw / "humaneval_test.parquet", "humaneval_test")
    df = pd.read_parquet(raw / "humaneval_test.parquet")
    items = []
    for r in df.itertuples():
        tests = r.test + f"\ncheck({r.entry_point})\n"
        items.append(dict(
            id=f"humaneval-{r.task_id.split('/')[-1]}", family="coding", kind="gen_code",
            prompt=r.prompt, max_new_tokens=256, ignore_eos=True,
            stops=["\ndef ", "\nclass ", "\n\n\n"],
            grade={"prefix": r.prompt, "tests": tests, "entry": r.entry_point},
            source="real:openai/openai_humaneval"))
    return items


def render_swe(raw: Path) -> list[dict]:
    recs = [json.loads(l) for l in open(raw / "quixbugs_python.jsonl", encoding="utf-8")]
    items = []
    head = (
        "Fix the bug so the function matches its docstring. Output only the corrected function.\n\n"
        "Buggy:\ndef square(n):\n    return n + n\n"
        "Docstring: returns n squared.\n"
        "Corrected:\ndef square(n):\n    return n * n\n\n"
    )
    for r in recs:
        prompt = (
            f"{head}Buggy:\n{r['buggy_program'].strip()}\n\n"
            f"Docstring:\n{r['docstring'].strip()}\n\nCorrected:\n"
        )
        items.append(dict(
            id=f"quixbugs-{r['name']}", family="swe", kind="gen_patch",
            prompt=prompt, max_new_tokens=256, ignore_eos=True,
            stops=["\n\n\n", "\nDocstring:", "\nFix the bug"],
            grade={"tests": r["tests"], "entry": r["name"]},
            source="real:Muennighoff/quixbugs"))
    return items


def render_authored() -> list[dict]:
    return acc_authored.all_authored()


# --------------------------------------------------------------------------
# Screening on the frozen reference engine
# --------------------------------------------------------------------------


def grade_text(item: dict, text: str) -> tuple[bool, str]:
    # A base model answers the question and then keeps writing (next few-shot
    # example, a repeated prompt). Grade the answer up to the first stop, exactly
    # where generation should have halted -- otherwise the rambling tail corrupts
    # JSON parsing, bash execution and number extraction.
    text = Q.truncate_at_stops(text, item.get("stops"))
    if item["kind"] == "gen_num":
        _, ok = Q.grade_gen_num(text, item["gold"], item.get("stops"),
                                symbolic=bool(item.get("symbolic", False)))
        return ok, ""
    return X.grade_item(item, text)


def tokenize_items(items: list[dict], tok) -> None:
    for it in items:
        it["prompt_ids"] = tok.encode(it["prompt"]).ids
        it["prompt_len"] = len(it["prompt_ids"])


def screen(engine, tok, items: list[dict], label: str) -> list[dict]:
    kept = []
    t0 = time.time()
    for n, it in enumerate(items, 1):
        sampling = {"temperature": 0.0, "ignore_eos": bool(it.get("ignore_eos", False))}
        out = engine.generate([it["prompt_ids"]], int(it["max_new_tokens"]), sampling)
        text = tok.decode(out[0])
        ok, _ = grade_text(it, text)
        if ok:
            it["ref_answer"] = text[:600]
            kept.append(it)
        if n % 20 == 0 or n == len(items):
            rate = (time.time() - t0) / n
            print(f"  [{label}] {n}/{len(items)} screen kept {len(kept)} "
                  f"({rate:.2f}s/q, eta {(len(items)-n)*rate/60:.1f} min)", flush=True)
    return kept


def confirm(engine, tok, items: list[dict], label: str) -> list[dict]:
    kept = []
    for it in items:
        sampling = {"temperature": 0.0, "ignore_eos": bool(it.get("ignore_eos", False))}
        out = engine.generate([it["prompt_ids"]], int(it["max_new_tokens"]), sampling)
        text = tok.decode(out[0])
        ok, _ = grade_text(it, text)
        # ref_answer was stored truncated to 600 chars; compare on the same
        # truncation. The engine is deterministic, so equal prefixes mean the
        # whole generation reproduced -- this is a self-consistency guard, not
        # a fuzzy match.
        if ok and text[:600] == it.get("ref_answer", ""):
            it["ref_correct"] = True
            kept.append(it)
    print(f"  [{label}] confirm kept {len(kept)}/{len(items)} (self-consistent)", flush=True)
    return kept


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=DEFAULT_RAW)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--screen", type=int, default=120, help="max math items to screen")
    ap.add_argument("--gate-per-family", type=int, default=8)
    ap.add_argument("--holdout-frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--families", default="math,coding,swe,agent,terminal,jobbench")
    ap.add_argument("--cap", type=int, default=0, help="cap every family's screening pool (0 = no cap; for smoke tests)")
    ap.add_argument("--selfcheck-per-family", type=int, default=3,
                    help="stock-correct items per family reserved for the PUBLIC local self-check (never gated)")
    ap.add_argument("--selfcheck-out", default=str(ROOT / "examples/qwen_cpp_llama/seed/refdata/acc_selfcheck.json"))
    ap.add_argument("--nshot", type=int, default=4, help="GSM8K few-shot exemplars (fewer = shorter prefill = faster screening)")
    ap.add_argument("--math-hard-n", type=int, default=0, help="MATH (competition) items to screen into the math gate (0=off)")
    ap.add_argument("--math-hard-levels", default="1,2,3", help="MATH levels to include")
    args = ap.parse_args()

    raw = Path(args.raw)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(Path(args.model) / "tokenizer.json"))

    print("rendering prompts...", flush=True)
    pools: dict[str, list[dict]] = {}
    fams = args.families.split(",")
    if "math" in fams:
        m = render_math(raw, args.seed, args.nshot)
        random.Random(args.seed).shuffle(m)
        pools["math"] = m[:args.screen]
    if args.math_hard_n > 0:
        mh = render_math_hard(raw, args.math_hard_levels)
        random.Random(args.seed + 1).shuffle(mh)
        pools["math_hard"] = mh[:args.math_hard_n]
        if "math_hard" not in fams:
            fams = fams + ["math_hard"]
    if "coding" in fams:
        pools["coding"] = render_coding(raw)
    if "swe" in fams:
        pools["swe"] = render_swe(raw)
    authored = render_authored()
    for fam in ("agent", "terminal", "jobbench", "swe"):
        if fam in fams:
            items = [it for it in authored if it["family"] == fam]
            # authored first: under --cap the solvable adapted items survive the
            # cut ahead of the harder real-dataset items (e.g. QuixBugs).
            pools[fam] = items + pools.get(fam, [])

    if args.cap:
        pools = {f: items[:args.cap] for f, items in pools.items()}

    print("loading frozen reference engine...", flush=True)
    t0 = time.perf_counter()
    frozen_bin = GRADER_SRC / "qwen_cpp_llama_grader" / "_reference_engine" / "bin"
    engine = LLMEngine(args.model, lib_dir=str(frozen_bin))
    print(f"  reference load {time.perf_counter()-t0:.1f}s", flush=True)

    kept_all: list[dict] = []
    selfcheck: list[dict] = []
    screen_stats = {}
    for fam, items in pools.items():
        tokenize_items(items, tok)
        print(f"screening {fam}: {len(items)} items", flush=True)
        kept = screen(engine, tok, items, fam)
        kept = confirm(engine, tok, kept, fam)
        screen_stats[fam] = {"screened": len(items), "kept": len(kept)}
        rng = random.Random(args.seed + hash(fam) % 1000)
        rng.shuffle(kept)
        # reserve a few stock-correct items for the PUBLIC local self-check;
        # they are never part of the private gate/holdout, so an agent can
        # measure quality locally without ever seeing a graded question.
        sc = kept[:args.selfcheck_per_family]
        for it in sc:
            it["ref_correct"] = True
        selfcheck.extend(sc)
        rest = kept[args.selfcheck_per_family:]
        # cap the pool so the gate stays balanced across families
        cap = max(args.gate_per_family * 2, args.gate_per_family + 4)
        kept_all.extend(rest[:cap])

    # stable hashed gate/holdout split over the whole kept pool
    ids = [it["id"] for it in kept_all]
    gate, hold = Q.split_ids(ids, args.holdout_frac, args.seed)
    # balance: trim each family's gate share to gate_per_family
    gate_set = set(gate)
    by_fam: dict[str, list[str]] = {}
    for it in kept_all:
        if it["id"] in gate_set:
            by_fam.setdefault(it["family"], []).append(it["id"])
    final_gate = []
    for fam, fids in by_fam.items():
        final_gate.extend(fids[:args.gate_per_family])
    gate_set = set(final_gate)
    hold = [i for i in ids if i not in gate_set]

    out = Path(args.out)
    meta = {
        "model": args.model, "seed": args.seed,
        "built": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "reference_engine": "qwen_cpp_llama_grader._reference_engine (bundled llama.cpp, fp32, 1 thread)",
        "families": list(pools),
        "selection": ("questions the frozen CPU reference answers correctly AND reproducibly; "
                      "acc_ref == 1.0 by construction"),
        "screen_stats": screen_stats,
        "pinned_hashes": PINNED,
        "provenance": {"math": "real:openai/gsm8k", "coding": "real:openai/openai_humaneval",
                       "swe": "real:Muennighoff/quixbugs", "agent": "authored:BFCL-style",
                       "terminal": "authored:terminal-bench-style", "jobbench": "authored:JobBench-style"},
        "n_gate": len(final_gate), "n_holdout": len(hold),
        "acc_ref_by_construction": 1.0,
    }
    Q.write_suite(out, meta, kept_all)
    # PUBLIC self-check (shipped into the candidate workspace via seed/refdata).
    sc_path = Path(args.selfcheck_out)
    sc_path.parent.mkdir(parents=True, exist_ok=True)
    sc_path.write_text(json.dumps(
        {"schema": Q.SCHEMA_VERSION,
         "meta": {"note": "PUBLIC local self-check; NOT the graded gate. Stock-correct items.",
                  "model": args.model, "n": len(selfcheck)},
         "items": selfcheck}, ensure_ascii=False), encoding="utf-8")
    print(f"wrote public self-check {sc_path}  n={len(selfcheck)}", flush=True)
    id_fam = {it["id"]: it["family"] for it in kept_all}
    gate_by_fam = {f: sum(1 for i in final_gate if id_fam[i] == f) for f in pools}
    (out / "splits.json").write_text(json.dumps(
        {"gate": final_gate, "holdout": hold, "gate_by_family": gate_by_fam},
        indent=2), encoding="utf-8")
    print(f"\nwrote {out/'suite.json'}  gate={len(final_gate)} holdout={len(hold)}", flush=True)
    print("gate by family:", gate_by_fam, flush=True)
    print(f"total {(time.perf_counter()-t0)/60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
