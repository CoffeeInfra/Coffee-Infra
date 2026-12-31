"""Grader for the FastWAM action-inference specialisation.

Score is latency speedup against the stock ``wan_va`` engine, under a tier-2
``token_exact`` (artifact_exact) contract: the generated normalized action chunk tokens must be **bit-identical** to stock on every scored and off-spec request,
reproducibly across repetitions. Only lossless changes are in scope.

Three facts shape this harness, borrowed from the qwen_image / h3_video siblings:

1. **Reference and candidate load sequentially.** One engine is ~25 GB resident;
   each role loads alone and runs its whole block. They never co-reside.

2. **Correctness needs no live reference.** Stock FastWAM is bit-exact
   reproducible under a fixed per-request RNG seed (verified intra- AND
   cross-process), so the stock token digests are frozen once into private
   refdata and every candidate is compared against them — for every prompt it is
   drawn. The gate is sha256 equality of the canonical token bytes, not a
   tolerance: tier 2 forbids any distance budget.

3. **Only reference timing can drift**, so it alone is re-measured. Cost is set
   by the shape (num_chunks), not the prompt, so a stock timing stays comparable
   across prompt draws.
"""

from __future__ import annotations

import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

from .workload import PromptPool, Scenario

WORKER = str(Path(__file__).resolve().parent / "_worker.py")


def _geomean(xs):
    xs = [x for x in xs if x > 0]
    if not xs:
        return 0.0
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


class _Worker:
    """One engine process, one role."""

    def __init__(self, role, codebase_path, model_dir, log_path, load_timeout, python,
                 device="cuda", input_img=None):
        self.role = role
        self.log_path = log_path
        self.load_timeout = load_timeout
        self.device = device
        self.input_img = input_img
        self._cmd = [python, "-u", WORKER, role, codebase_path, model_dir, device]
        self.codebase_path = codebase_path
        self.proc = None
        self.ready = {}

    def __enter__(self):
        self._log = open(self.log_path, "wb")
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)  # the host image points it at the broken system stack
        if self.input_img:
            env["LINGBOT_INPUT_IMG"] = self.input_img
        if self.role == "cand":
            # _worker.py does `import lingbot_spec` for this role; the overlay
            # package lives at the root of the candidate checkout. "ref" must
            # NOT get it: that role is stock by definition.
            env["PYTHONPATH"] = self.codebase_path
        self.proc = subprocess.Popen(
            self._cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
            text=True, bufsize=1, env=env,
        )
        self.ready = self._await("ready", self.load_timeout)
        return self

    def __exit__(self, *exc):
        try:
            if self.proc is not None and self.proc.poll() is None:
                self.proc.stdin.write(json.dumps({"cmd": "exit"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=60)
        except Exception:
            if self.proc is not None:
                self.proc.kill()
        self._log.close()
        return False

    def _await(self, event, timeout):
        import select
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"{self.role} worker: no '{event}' within {timeout:.0f}s")
            readable, _, _ = select.select([self.proc.stdout], [], [], min(remaining, 0.5))
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"{self.role} worker exited {self.proc.returncode} before '{event}'")
            if not readable:
                continue
            line = self.proc.stdout.readline()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("event") == event:
                return msg
            if msg.get("event") in ("error", "gen_error"):
                raise RuntimeError(f"{self.role}: {msg.get('detail')}\n{msg.get('traceback', '')}")

    def gen(self, spec, timeout, dump_to=None):
        payload = {"cmd": "gen", "spec": spec}
        if dump_to:
            payload["dump_to"] = dump_to
        t0 = time.perf_counter()
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        msg = self._await("done", timeout)
        msg["wall_s"] = time.perf_counter() - t0
        return msg


class Grader:
    codebase_path: str
    private_dir: str
    eval_logs_dir: str
    args: dict
    timeout: int

    # --- helpers -------------------------------------------------------------

    def _fail(self, reason, **extra):
        meta = {
            "correctness": {
                "passed": False, "level": self.args.get("equivalence_tier", "artifact_exact"),
                "tier_rank": int(self.args.get("tier_rank", 2)), "offspec_checked": False,
                "reason": reason,
            },
            "objectives": {},
        }
        meta.update(extra)
        return {"score": 0.0, "feedback": reason, "metadata": meta}

    def _logs(self):
        p = Path(self.eval_logs_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def _worker_python(self):
        py = self.args.get("worker_python") or sys.executable
        if not Path(py).is_file():
            raise RuntimeError(f"worker_python does not exist: {py}")
        return py

    @staticmethod
    def _seed_for(prompt_idx):
        return 1_000_000 + prompt_idx

    # --- evaluation ----------------------------------------------------------

    def evaluate(self):
        a = self.args
        logs = self._logs()

        scored = [Scenario.from_dict(d) for d in a["shapes"]]
        offspec = [Scenario.from_dict(d) for d in a.get("offspec_shapes", [])]
        reps = int(a.get("repetitions", 3))
        off_reps = int(a.get("offspec_repetitions", 2))
        warmup = int(a.get("warmup_rounds", 1))
        req_timeout = float(a.get("request_timeout", 900))
        load_timeout = float(a.get("load_timeout", 3600))

        pool = PromptPool.load(Path(self.private_dir) / "taskdata" / "prompts.json")
        ref_file = a.get("reference_file", "reference.json")
        refdata = json.loads((Path(self.private_dir) / "taskdata" / ref_file).read_text())

        wseed = int(os.environ.get("SPEC_WORKLOAD_SEED", time.time_ns() % (2 ** 31)))
        rng = random.Random(wseed)

        draws = {}
        for scen in scored:
            draws[scen.name] = pool.draw(rng, reps)
        for scen in offspec:
            draws[scen.name] = pool.draw(rng, off_reps)

        # Grouped by scenario, NOT round-robin across scenarios.
        #
        # Every action_horizon is its own torch.compile(fullgraph=True) +
        # reduce-overhead CUDA graph. Cycling the shape on every request forces
        # repeated graph re-capture: measured on this GB200 as 9-20% pair spread
        # with candidate == stock (true ratio 1.000), while the engine's own
        # warm spread is +-2%. Grouped bench evidence: per shape, rep1 costs
        # 0.35-0.51 s (compile/capture) and reps 2-5 land in 0.099-0.113 s.
        # That re-capture noise is larger than the few-percent gains this task
        # searches for, and raising reps cannot remove it because the cost
        # recurs on every switch rather than once per shape.
        #
        # Both roles run this identical order, so the original fairness intent
        # ("drift hits both roles alike") is preserved; one block is ~10 s, so
        # drift within a block is negligible next to the re-capture artefact.
        # Aggregation (median of per-block medians), the digest gate and the
        # off-spec checks are unchanged.
        plan = []
        for scen, is_scored in [(s, True) for s in scored] + [(s, False) for s in offspec]:
            for idx, prompt in draws[scen.name]:
                plan.append((scen, idx, prompt, self._seed_for(idx), is_scored))

        model_dir = a["pipeline_dir"]
        input_img = a.get("input_img_path")

        def run_block(role, codebase, dump_root):
            times = {}
            digests = {}
            dump_map = {}
            dumped_scens = set()
            with _Worker(role, codebase, model_dir, logs / f"{role}_stderr.log",
                         load_timeout, self._worker_python(),
                         device=a.get("device", "cuda"), input_img=input_img) as w:
                ready = dict(w.ready)
                warm = plan[0]
                for _ in range(warmup):
                    w.gen(warm[0].request(warm[2], warm[3]), req_timeout)
                for (scen, idx, prompt, seed, is_scored) in plan:
                    dump_to = None
                    if dump_root is not None and scen.name not in dumped_scens:
                        d = dump_root / f"{scen.key()}__{idx}"
                        dump_to = str(d)
                        dump_map[(scen.key(), idx)] = str(d)
                        dumped_scens.add(scen.name)
                    r = w.gen(scen.request(prompt, seed), req_timeout, dump_to=dump_to)
                    times.setdefault(scen.name, []).append(r["wall_s"])
                    if r.get("digest"):
                        digests.setdefault((scen.key(), idx), []).append(r["digest"])
            return ready, times, digests, dump_map

        pairs = max(1, int(a.get("measure_pairs", 3)))

        if a.get("burn_first_block", True):
            try:
                run_block("cand", self.codebase_path, None)
            except Exception as exc:
                return self._fail(f"candidate engine failed: {type(exc).__name__}: {exc}")

        cand_blocks, ref_blocks = [], []
        cand_ready, ref_ready, verdict = {}, {}, None
        cand_digests = {}
        for i in range(pairs):
            try:
                cr, ct, cd, dm = run_block(
                    "cand", self.codebase_path, logs / "cand_tensors" if i == 0 else None)
            except Exception as exc:
                return self._fail(f"candidate engine failed: {type(exc).__name__}: {exc}")
            cand_blocks.append(ct)
            if i == 0:
                cand_ready = cr
                cand_digests = cd
                # Gate exactness before spending the remaining pairs.
                verdict = self._check_exactness(cd, refdata, logs)
                if not verdict["passed"]:
                    return self._fail(verdict["reason"], correctness_detail=verdict)
            try:
                rr, rt, _, _ = run_block("ref", self.codebase_path, None)
            except Exception as exc:
                return self._fail(f"reference timing failed: {type(exc).__name__}: {exc}")
            ref_blocks.append(rt)
            if i == 0:
                ref_ready = rr

        def _ratios(name):
            out = []
            for ct, rt in zip(cand_blocks, ref_blocks):
                c = statistics.median(ct.get(name) or [0])
                r = statistics.median(rt.get(name) or [0])
                if c > 0 and r > 0:
                    out.append(r / c)
            return out

        def _block_median(blocks, name):
            vals = [statistics.median(b[name]) for b in blocks if b.get(name)]
            return statistics.median(vals) if vals else 0.0

        per_scenario, pair_spread = {}, {}
        for scen in scored:
            rs = _ratios(scen.name)
            if not rs:
                return self._fail(f"missing timing for scored scenario {scen.name}")
            per_scenario[scen.name] = statistics.median(rs)
            pair_spread[scen.name] = (
                (max(rs) - min(rs)) / statistics.median(rs) if len(rs) > 1 else 0.0)
        score = _geomean(list(per_scenario.values()))

        off_speedups = {}
        for scen in offspec:
            rs = _ratios(scen.name)
            if rs:
                off_speedups[scen.name] = statistics.median(rs)

        objectives = {"load_s": float(cand_ready.get("load_s", 0.0))}
        for name, sp in per_scenario.items():
            objectives[f"{name}_speedup"] = sp

        lines = [f"{score:.3f}x geomean latency speedup (tokens bit-exact; "
                 f"{len(per_scenario)} scored scenarios)."]
        for name, sp in per_scenario.items():
            c = _block_median(cand_blocks, name)
            r = _block_median(ref_blocks, name)
            spread = pair_spread.get(name, 0.0)
            lines.append(f"  {name}: {sp:.3f}x  cand {c:.3f}s vs stock {r:.3f}s"
                         + (f"  (spread over {pairs} pairs: {spread * 100:.1f}%)"
                            if spread else ""))
        if off_speedups:
            lines.append("  off-spec: " + ", ".join(f"{k} {v:.3f}x" for k, v in sorted(off_speedups.items())))

        return {
            "score": score,
            "feedback": "\n".join(lines),
            "metadata": {
                "correctness": {
                    "passed": True, "level": "artifact_exact", "tier_rank": 2,
                    "offspec_checked": bool(off_speedups),
                    "exactness": verdict,
                },
                "objectives": objectives,
                "scenarios": {name: {"cand_s": _block_median(cand_blocks, name),
                                     "ref_s": _block_median(ref_blocks, name),
                                     "pair_ratios": _ratios(name),
                                     "pair_spread": pair_spread.get(name, 0.0)}
                              for name in per_scenario},
                "measure_pairs": pairs,
                "offspec_scenarios": off_speedups,
                "load_s": cand_ready.get("load_s"),
                "reference_load_s": ref_ready.get("load_s"),
                "overlay": cand_ready.get("overlay", []),
                "overridden_modules": cand_ready.get("overridden", []),
                "fingerprint": self._fingerprint(cand_ready.get("overlay", [])),
            },
        }

    @staticmethod
    def _fingerprint(overlay: list[str]) -> dict:
        """File-level no-op fingerprint (dict, as speccomp.executor expects)."""
        if not overlay:
            return {"verdict": "identical", "detail": "overlay is empty — nothing shadowed",
                    "scenario": "overlay"}
        return {"verdict": "differs", "detail": f"{len(overlay)} module(s): "
                + ", ".join(overlay[:8]), "scenario": "overlay"}

    # --- exactness gate (tier 2: bit-identical tokens) -----------------------

    def _check_exactness(self, cand_digests, refdata, logs):
        """Every drawn request's token digest must equal the frozen stock digest,
        and be identical across the candidate's own repetitions."""
        failures = []
        checked = 0
        mismatches = 0
        for (skey, idx), digs in sorted(cand_digests.items()):
            ref = refdata.get(f"{skey}||{idx}")
            if ref is None:
                failures.append(f"{skey}__{idx}: no frozen stock reference")
                continue
            ref_sha = ref["digests"]["sha256"]
            shas = [d["sha256"] for d in digs]
            checked += 1
            # reproducibility across the candidate's own repetitions
            if len(set(shas)) != 1:
                mismatches += 1
                failures.append(f"{skey}__{idx}: candidate not reproducible across reps ({len(set(shas))} distinct)")
                continue
            if shas[0] != ref_sha:
                mismatches += 1
                failures.append(f"{skey}__{idx}: token digest differs from stock")
        mismatch_frac = (mismatches / checked) if checked else 1.0
        metrics = {"token_mismatch_frac": mismatch_frac, "token_mismatches": float(mismatches)}
        (logs / "exactness.json").write_text(json.dumps(
            {"checked": checked, "mismatches": mismatches,
             "token_mismatch_frac": mismatch_frac, "failures": failures}, indent=2))
        if not checked:
            return {"passed": False, "reason": "exactness gate compared nothing",
                    "metrics": metrics}
        reason = ("; ".join(failures[:3]) if failures
                  else f"{checked} requests bit-exact vs stock")
        return {"passed": not failures, "checked": checked, "mismatches": mismatches,
                "metrics": metrics, "reason": reason}
