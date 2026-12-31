"""Tier-3 accuracy-gated grader for the Qwen3.8-Flash-Next NVFP4 vLLM case.

The lossy sibling of `qwen38_flash_grader`. Where that one gates on a calibrated
logprob column + decode self-consistency (a noise allowance, not a quality
budget), this one gates on the TRUE metric: the candidate's accuracy on a hard
six-category bench (math / coding / agent / terminal / jobbench / swe) that the
stock engine was screened to solve. The score is still wall-clock speedup on the
inherited eight-shape timing workload. This mirrors `lingbot_va_quality`, which
gates on real LIBERO success rate instead of a tensor proxy.

Two enforced gates, one score:

* **Length** (on the timing workload). Under ignore_eos every row is exactly as
  long as asked; with EOS honoured an early stop must be an EOS. A truncated
  answer is a faster answer, and nothing else would catch it.
* **Accuracy** (the regression indicator). The candidate runs the full private
  bench; per category its accuracy must stay >= the frozen stock baseline minus
  `tolerance_points`. A drop beyond tolerance on ANY category fails the
  candidate. Approximation (reduced precision, sparser attention, relaxed MTP
  acceptance, fewer experts) is legal iff the bench accuracy survives it.

Score = geometric mean over the scored shapes of the per-prompt speedup
(stock time / candidate time), stock re-timed in the same evaluation
(`ref_timing: per_eval`) on the same drawn prompts.

The engine worker only ever sees ordinary `gen` (timing) and `chat` (bench)
requests; the bench loop and verifiers live on the coordinator side, so a
candidate overlay cannot see or specialise them.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import random
import re
import select
import statistics
import subprocess
import sys
import time
from pathlib import Path

from .workload import Scenario, Workload, request_spec
from .bench.runner import Runner, PROFILES
from .bench.sandbox import SandboxEnv
from .bench.agent_env import DbEnv
from .bench import verify as bench_verify

WORKER = str(Path(__file__).resolve().parent / "_worker.py")


def _geomean(xs):
    xs = [x for x in xs if x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else 0.0


def _mad(xs):
    if len(xs) < 2:
        return 0.0
    m = statistics.median(xs)
    return statistics.median([abs(x - m) for x in xs]) / m if m > 0 else 0.0


def _open_gpu_lock(path):
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        os.fchmod(fd, 0o666)
    except OSError:
        pass
    return os.fdopen(fd, "w")


class _EngineWedge(TimeoutError):
    pass


class _Worker:
    """One engine process, one role. Context-managed so a crash still reaps it."""

    def __init__(self, role, codebase_path, engine_cfg_path, log_path, load_timeout, python):
        self.role = role
        self.log_path = log_path
        self.load_timeout = load_timeout
        self._cmd = [python, "-u", WORKER, role, codebase_path, str(engine_cfg_path)]
        self.proc = None
        self.ready = {}

    def __enter__(self):
        self._log = open(self.log_path, "wb")
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        self.proc = subprocess.Popen(self._cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self._log, text=True, bufsize=1, env=env)
        self.ready = self._await("ready", self.load_timeout)
        return self

    def _reap_gpu_descendants(self):
        if not self.proc:
            return []
        try:
            out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=60).stdout
        except Exception:
            return []
        gpu_pids = {int(x) for x in out.split() if x.strip().isdigit()}
        killed = []
        for pid in gpu_pids:
            if self._is_descendant(pid, self.proc.pid):
                try:
                    os.kill(pid, 9)
                    killed.append(pid)
                except ProcessLookupError:
                    pass
        if killed:
            deadline = time.time() + 180
            while time.time() < deadline:
                try:
                    used = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                                               "--format=csv,noheader,nounits"],
                                              capture_output=True, text=True, timeout=60).stdout.strip())
                except Exception:
                    break
                if used < 2000:
                    break
                time.sleep(2)
        return killed

    @staticmethod
    def _is_descendant(pid, ancestor):
        seen = 0
        while pid > 1 and seen < 40:
            if pid == ancestor:
                return True
            try:
                ppid = int(Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1].split()[1])
            except Exception:
                return False
            pid, seen = ppid, seen + 1
        return False

    def __exit__(self, *exc):
        raised = exc[0] if exc and exc[0] else None
        try:
            if self.proc is not None:
                self.reaped = self._reap_gpu_descendants()
                if self.proc.poll() is None:
                    try:
                        self.proc.stdin.write(json.dumps({"cmd": "exit"}) + "\n")
                        self.proc.stdin.flush()
                    except Exception:
                        pass
                    if raised is not None:
                        self.proc.kill()
                        try:
                            self.proc.wait(timeout=60)
                        except subprocess.TimeoutExpired:
                            pass
                    else:
                        try:
                            self.proc.wait(timeout=180)
                        except subprocess.TimeoutExpired:
                            self.proc.kill()
                            self.proc.wait(timeout=60)
            else:
                self.reaped = self._reap_gpu_descendants()
        finally:
            self._log.close()
        return False

    def _await(self, event, timeout):
        events = (event,) if isinstance(event, str) else tuple(event)
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _EngineWedge(f"{self.role} worker: no '{event}' within {timeout:.0f}s")
            readable, _, _ = select.select([self.proc.stdout], [], [], min(remaining, 0.5))
            if self.proc.poll() is not None:
                raise RuntimeError(f"{self.role} worker exited with code {self.proc.returncode} "
                                   f"before '{event}'; see {self.log_path.name}")
            if not readable:
                continue
            line = self.proc.stdout.readline()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("event") in events:
                return msg
            if msg.get("event") in ("error", "gen_error", "chat_error"):
                raise RuntimeError(f"{self.role}: {msg.get('detail')}\n{msg.get('traceback', '')}")

    def gen(self, spec, timeout):
        t0 = time.perf_counter()
        self.proc.stdin.write(json.dumps({"cmd": "gen", "spec": spec}) + "\n")
        self.proc.stdin.flush()
        msg = self._await("done", timeout)
        msg["wall_s"] = time.perf_counter() - t0
        return msg

    def chat(self, messages, tools, sampling, max_tokens, timeout):
        self.proc.stdin.write(json.dumps({"cmd": "chat", "messages": messages, "tools": tools,
                                          "sampling": sampling, "max_tokens": max_tokens}) + "\n")
        self.proc.stdin.flush()
        return self._await("chatted", timeout)

    def profile(self, spec, n1, n2, timeout):
        self.proc.stdin.write(json.dumps({"cmd": "profile", "spec": spec, "n1": int(n1), "n2": int(n2)}) + "\n")
        self.proc.stdin.flush()
        msg = self._await(("profiled", "profile_error"), timeout)
        if msg.get("event") == "profile_error":
            raise RuntimeError(msg.get("detail") or "profile failed")
        return msg


def _check_lengths(scen, rows, finish):
    want = scen.gen_lengths()
    if len(rows) != len(want):
        return f"{len(rows)} sequence(s) returned for a batch of {len(want)}"
    ignore_eos = bool(scen.sampling.get("ignore_eos", False))
    for i, (r, n) in enumerate(zip(rows, want)):
        if len(r) > n:
            return f"row {i}: {len(r)} tokens, more than the {n} asked for"
        if ignore_eos and len(r) != n:
            return f"row {i}: {len(r)} tokens, ignore_eos asks for exactly {n}"
        why = finish[i] if finish and i < len(finish) else None
        if not ignore_eos and len(r) < n and why != "stop":
            return f"row {i} stopped at {len(r)} of {n} tokens without an EOS ({why})"
    return None


def time_plan(gen, items, spec_of):
    """The one timing routine both sides of the score use (warm per scenario,
    then round-robin repetitions). See qwen38_flash_grader.time_plan."""
    warmed = set()
    for scen, _idx, entry, _reps in items:
        if scen.name not in warmed:
            warmed.add(scen.name)
            gen(spec_of(scen, entry))
    times = {}
    outputs = {}
    shape_errors = []
    peak = 0.0
    for r in range(max((it[3] for it in items), default=0)):
        for scen, idx, entry, reps in items:
            if r >= reps:
                continue
            res = gen(spec_of(scen, entry))
            key = (scen.name, idx)
            times.setdefault(key, []).append(float(res["wall_s"]))
            peak = max(peak, float(res.get("peak_mib", 0.0)))
            why = _check_lengths(scen, res.get("token_ids") or [], res.get("finish_reasons"))
            if why:
                shape_errors.append({"scenario": scen.name, "prompt": idx, "rep": r,
                                     "issue": f"wrong output length: {why}"})
            if r == 0:
                outputs[key] = res.get("token_ids") or []
    return {"times": times, "outputs": outputs, "peak": peak, "shape_errors": shape_errors}


class Grader:
    codebase_path: str
    private_dir: str
    eval_logs_dir: str
    args: dict
    timeout: int

    def _fail(self, reason, **extra):
        meta = {"correctness": {"passed": False, "level": self.args.get("equivalence_tier", "quality_budget"),
                                "tier_rank": int(self.args.get("tier_rank", 3)),
                                "offspec_checked": False, "reason": reason}, "objectives": {}}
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

    def _engine_cfg(self, logs):
        cfg = dict(self.args.get("engine") or {})
        cfg["model"] = self.args["model_dir"]
        p = logs / "engine_cfg.json"
        p.write_text(json.dumps(cfg, indent=2))
        return p

    # ------------------------------------------------------------- evaluation

    def evaluate(self):
        a = self.args
        logs = self._logs()
        scored = [Scenario.from_dict(d) for d in a["scenarios"]]
        offspec = [Scenario.from_dict(d) for d in a.get("offspec", [])]
        n_entries = int(a.get("entries_per_eval", 3))
        reps = int(a.get("reps_per_entry", 2))
        n_off = int(a.get("offspec_entries_per_eval", 2))
        off_reps = int(a.get("offspec_reps_per_entry", 1))

        taskdata = Path(self.private_dir) / a.get("taskdata_dir", "taskdata")
        workload = Workload.load(taskdata)
        images_dir = taskdata / "images"

        wseed = int(os.environ.get("SPEC_WORKLOAD_SEED", time.time_ns() % (2 ** 31)))
        rng = random.Random(wseed)
        plan = []
        for scen in scored:
            for idx, entry in workload.pick(rng, scen, n_entries):
                plan.append((scen, idx, entry, reps, True))
        for scen in offspec:
            for idx, entry in workload.pick(rng, scen, n_off):
                plan.append((scen, idx, entry, off_reps, False))

        lock_path = a.get("gpu_lock_path", "/tmp/qwen38_quality_gpu.lock")
        with _open_gpu_lock(lock_path) as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                return self._measure(plan, scored, offspec, workload, images_dir, logs, wseed, taskdata)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _measure(self, plan, scored, offspec, workload, images_dir, logs, wseed, taskdata):
        a = self.args
        engine_cfg_path = self._engine_cfg(logs)
        retries = 1 + int(a.get("block_retries", 1))
        req_timeout = float(a.get("request_timeout", 1800))
        load_timeout = float(a.get("load_timeout", 7200))

        def spec_of(scen, entry):
            return request_spec(scen, entry, workload.passages, images_dir)

        bench_tasks = self._load_bench_tasks(taskdata)
        baseline = json.loads((taskdata / "baseline_acc.json").read_text())

        def run_candidate_block():
            with _Worker("cand", self.codebase_path, engine_cfg_path,
                         logs / "cand_stderr.log", load_timeout, self._worker_python()) as w:
                ready = dict(w.ready)
                gen = lambda spec: w.gen(spec, req_timeout)
                timed = time_plan(gen, [(s, i, e, r) for (s, i, e, r, _) in plan], spec_of)
                # Accuracy bench AFTER the timed block (it is long and untimed by
                # the score). One engine, seed 0. A CHANGED engine is gated on a
                # fresh random math subset each eval -- an unbiased sample of the
                # full curated pool, so the search has no fixed canary set to
                # overfit. The unmodified engine (baseline/check) runs the full
                # bench. Non-math categories always run in full.
                # The baseline (seed's initial commit, no candidate commits) runs the
                # FULL bench; candidate commits are gated on a fresh random math subset.
                # Commit-depth detection works whether the seed is stock or a champion
                # overlay, so the baseline is never exposed to an unlucky sample draw.
                changed = self._is_candidate(ready)
                tasks, sample_meta = self._sample_math(bench_tasks, wseed,
                                                       int(a.get("math_sample_n", 20)), changed)
                (logs / "bench_sample.json").write_text(json.dumps(sample_meta, indent=2))
                bench = self._run_bench(w, tasks, logs, taskdata)
                prof = (self._profile(w, plan, spec_of) if a.get("profile", True)
                        else {"by_scenario": {}, "errors": ["disabled"]})
            return {"ready": ready, "timed": timed, "bench": bench, "profile": prof,
                    "bench_sample": sample_meta}

        try:
            for attempt in range(1, retries + 1):
                try:
                    cb = run_candidate_block()
                    break
                except _EngineWedge as exc:
                    if attempt == retries:
                        raise
                    print(f"    [retry] candidate wedge attempt {attempt} ({exc}); reloading", flush=True)
        except Exception as exc:
            return self._fail(f"candidate engine failed: {type(exc).__name__}: {exc}")

        cand_ready = cb["ready"]
        cand_times = cb["timed"]["times"]

        # ---- gate 1: lengths on the timing workload -------------------------
        if cb["timed"]["shape_errors"]:
            d = cb["timed"]["shape_errors"][0]
            return self._fail(f"wrong output length on {d['scenario']} prompt {d['prompt']}: {d['issue']}",
                              correctness_detail={"shape_errors": cb["timed"]["shape_errors"],
                                                  "bench_sample": cb["bench_sample"]})

        # ---- gate 2: accuracy vs the frozen stock baseline ------------------
        verdict = self._check_accuracy(cb["bench"], baseline, logs)
        verdict["bench_sample"] = cb["bench_sample"]
        if not verdict["passed"]:
            return self._fail(verdict["reason"], correctness_detail=verdict)

        # ---- reference timing ----------------------------------------------
        try:
            ref_times, ref_meta = self._reference_times(scored, offspec, engine_cfg_path,
                                                        workload, spec_of, req_timeout,
                                                        load_timeout, logs, plan)
        except Exception as exc:
            return self._fail(f"reference timing failed: {type(exc).__name__}: {exc}")

        # ---- score ----------------------------------------------------------
        def entry_ratios(scen):
            out = {}
            for (s, idx, _e, _r, _sc) in plan:
                if s.name != scen.name:
                    continue
                c = statistics.median(cand_times.get((s.name, idx)) or [0.0])
                ref = ref_times.get(f"{s.name}:{idx}")
                if ref and c > 0:
                    out[idx] = ref / c
            return out

        per_scenario, per_entry = {}, {}
        for scen in scored:
            ratios = entry_ratios(scen)
            if not ratios:
                return self._fail(f"missing timing for scored scenario {scen.name}")
            per_entry[scen.name] = ratios
            per_scenario[scen.name] = _geomean(list(ratios.values()))
        score = _geomean(list(per_scenario.values()))

        off_speedups = {}
        for scen in offspec:
            ratios = entry_ratios(scen)
            if ratios:
                per_entry[scen.name] = ratios
                off_speedups[scen.name] = _geomean(list(ratios.values()))

        def all_times(name):
            return [t for (s, i), ts in cand_times.items() if s == name for t in ts]

        kernel_report = cand_ready.get("kernels") or {}
        kernel_used = bool(kernel_report.get("loaded") or kernel_report.get("built"))
        objectives = {"load_s": float(cand_ready.get("load_s", 0.0))}
        for name, sp in per_scenario.items():
            objectives[f"{name}_speedup"] = sp
            objectives[f"{name}_s"] = statistics.median(all_times(name))
        for name, sp in off_speedups.items():
            objectives[f"offspec_{name}_speedup"] = sp
        off_ratios = [r for n in off_speedups for r in per_entry[n].values()]
        if off_speedups:
            objectives["offspec_speedup"] = _geomean(list(off_speedups.values()))
            objectives["offspec_mad"] = _mad(off_ratios)
        objectives["device_peak_mib"] = float(cb["timed"]["peak"])
        objectives["bench_acc"] = verdict["overall_acc"]
        for cat, d in verdict["categories"].items():
            objectives[f"acc_{cat}"] = d["cand_acc"]

        overlay = cand_ready.get("overlay", [])
        feedback = self._feedback(per_scenario, per_entry, off_speedups, cand_times,
                                  ref_times, ref_meta, overlay, verdict)
        profile_meta = self._profile_meta(cb.get("profile") or {}, scored, all_times)

        def scen_meta(s):
            ts = all_times(s.name)
            ratios = per_entry.get(s.name, {})
            return {"cand_s": statistics.median(ts), "median_s": statistics.median(ts),
                    "reps": ts, "mad": _mad(list(ratios.values())),
                    "entry_speedups": {str(k): v for k, v in ratios.items()},
                    "ref_median_s": statistics.median([ref_times[f"{s.name}:{i}"] for i in ratios
                                                       if f"{s.name}:{i}" in ref_times] or [0.0])}

        return {
            "score": float(score),
            "feedback": feedback,
            "metadata": {
                "objectives": objectives,
                "correctness": {"passed": True, "level": a.get("equivalence_tier", "quality_budget"),
                                "tier_rank": int(a.get("tier_rank", 3)), "offspec_checked": bool(offspec),
                                "reason": verdict["reason"], "accuracy": verdict},
                "fingerprint": self._fingerprint(overlay, kernel_used),
                "scenarios": {s.name: scen_meta(s) for s in scored},
                "offspec_scenarios": {name: float(sp) for name, sp in off_speedups.items()},
                "offspec_detail": {s.name: scen_meta(s) for s in offspec if s.name in per_entry},
                "overlay": overlay,
                "overridden_modules": cand_ready.get("overridden", []),
                "kernels": kernel_report,
                "kernel_sources": kernel_report.get("files", []),
                "measurement_noise": {s.name: _mad(list(per_entry[s.name].values())) for s in scored},
                "workload_seed": wseed,
                "bench_sample": cb["bench_sample"],
                "reference": ref_meta,
                "environment": {"vllm": cand_ready.get("vllm_version"), "torch": cand_ready.get("torch_version"),
                                "device": cand_ready.get("device")},
                "load_s": cand_ready.get("load_s"),
                **profile_meta,
            },
        }

    # ------------------------------------------------------------------ bench

    def _is_candidate(self, ready):
        """True if the codebase under test differs from the seed's ROOT commit tree
        (a real candidate), False for the baseline. build_baseline commits an empty
        plan ON TOP of the seed, so commit depth alone misclassifies it; comparing the
        tree to the root commit (rev-list --max-parents=0) is robust: the baseline and
        any no-op have an identical tree, a candidate that changed code does not.
        Falls back to the overlay/kernel heuristic if git is unavailable."""
        try:
            root = subprocess.run(["git", "-C", self.codebase_path, "rev-list", "--max-parents=0", "HEAD"],
                                  capture_output=True, text=True, timeout=120)
            if root.returncode == 0 and root.stdout.strip():
                d = subprocess.run(["git", "-C", self.codebase_path, "diff", "--quiet",
                                    root.stdout.strip(), "HEAD"],
                                   capture_output=True, text=True, timeout=120)
                if d.returncode in (0, 1):
                    return d.returncode == 1
        except Exception:
            pass
        kr = ready.get("kernels") or {}
        return bool(ready.get("overlay")) or bool(kr.get("loaded") or kr.get("built"))

    def _sample_math(self, tasks, wseed, n, changed):
        """Per-eval random math subset for candidate engines; full bench for baseline.

        Stratified by problem source with proportional largest-remainder
        allocation, seeded by the eval's workload seed: a wedge retry redraws
        the SAME subset, and any grade can be replayed from its recorded ids.
        Non-math categories always run in full -- they sit at the tolerance
        floor (n~10) where subsampling adds noise without saving much time.
        """
        math_tasks = [t for t in tasks if t.get("category") == "math"]
        others = [t for t in tasks if t.get("category") != "math"]
        if not changed or n <= 0 or len(math_tasks) <= n:
            return tasks, {"mode": "full",
                           "reason": "baseline (seed commit)" if not changed else "pool <= cap",
                           "math_pool": len(math_tasks), "math_drawn": len(math_tasks),
                           "wseed": wseed}
        by_src = {}
        for t in math_tasks:
            m = re.match(r"^math/(.+)_\d+$", t["id"])
            by_src.setdefault(m.group(1) if m else "other", []).append(t)
        total = len(math_tasks)
        alloc = {s: len(ts) * n / total for s, ts in by_src.items()}
        base = {s: int(x) for s, x in alloc.items()}
        for s in sorted(by_src, key=lambda s: alloc[s] - base[s], reverse=True)[:n - sum(base.values())]:
            base[s] += 1
        rng = random.Random(wseed)
        drawn = []
        for s, ts in sorted(by_src.items()):
            drawn.extend(rng.sample(ts, base[s]))
        meta = {"mode": "sample", "math_pool": total, "math_drawn": len(drawn),
                "by_source": {s: base[s] for s in sorted(base)}, "wseed": wseed,
                "ids": sorted(t["id"] for t in drawn)}
        return others + drawn, meta

    def _load_bench_tasks(self, taskdata):
        tasks_dir = taskdata / self.args.get("bench_tasks_dir", "tasks")
        tasks = []
        for tj in sorted(tasks_dir.glob("*/task.json")):
            t = json.loads(tj.read_text())
            t["_dir"] = str(tj.parent)
            tasks.append(t)
        if not tasks:
            raise RuntimeError(f"no bench tasks under {tasks_dir}; run make_refdata.py")
        return tasks

    def _run_bench(self, w, tasks, logs, taskdata):
        a = self.args
        verify_python = a.get("verify_python", "/opt/venv/bin/python")
        # The verifiers travel with the private taskdata (make_refdata bundles
        # them), so this resolves in the run workspace regardless of layout.
        dispatch = Path(a.get("verify_dispatch") or (taskdata / "tools" / "verify_dispatch.py"))
        if not dispatch.is_file():
            dispatch = Path(__file__).resolve().parents[3] / "tools" / "verify_dispatch.py"
        sandbox_root = Path(a.get("sandbox_root", "/tmp/q38q_sandbox"))
        sandbox_root.mkdir(parents=True, exist_ok=True)
        chat_timeout = float(a.get("chat_timeout", 1800))

        def chat(messages, tools, sampling, max_tokens):
            return w.chat(messages, tools, sampling, max_tokens, chat_timeout)

        runner = Runner(chat, sandbox_root=sandbox_root, verify_python=verify_python,
                        dispatch=dispatch, tools_timeout=float(a.get("verify_timeout", 600)))
        results = []
        bdir = logs / "bench"
        bdir.mkdir(exist_ok=True)
        for t in tasks:
            try:
                res = runner.run_task(t, seed=0, transcript_dir=bdir)
            except Exception as exc:
                res = {"id": t["id"], "category": t["category"], "passed": False,
                       "error": f"{type(exc).__name__}: {exc}"[:300]}
            results.append(res)
            print(f"    [bench] {res['id']}: {'PASS' if res.get('passed') else 'FAIL'} "
                  f"({res.get('turns', '?')} turns, {res.get('tokens', '?')} tok)", flush=True)
        (logs / "bench_results.json").write_text(json.dumps(results, indent=2))
        return results

    def _check_accuracy(self, results, baseline, logs):
        a = self.args
        tol = float(a.get("tolerance_points", 10.0)) / 100.0
        by_cat = {}
        for r in results:
            by_cat.setdefault(r["category"], []).append(bool(r.get("passed")))
        base_cats = baseline.get("categories") or {}
        categories = {}
        failures = []
        all_pass = []
        for cat, passes in sorted(by_cat.items()):
            acc = sum(passes) / len(passes)
            all_pass.extend(passes)
            base = float(base_cats.get(cat, {}).get("acc", 1.0))
            cat_tol = float(a.get("tolerance_by_category", {}).get(cat, tol * 100)) / 100.0
            categories[cat] = {"cand_acc": acc, "baseline_acc": base, "n": len(passes),
                               "delta_pt": (acc - base) * 100, "tolerance_pt": cat_tol * 100}
            if acc < base - cat_tol:
                failures.append(f"{cat}: acc {acc * 100:.1f}% < baseline {base * 100:.1f}% "
                                f"- {cat_tol * 100:.1f}pt")
        overall = sum(all_pass) / len(all_pass) if all_pass else 0.0
        base_overall = float(baseline.get("overall", 1.0))
        overall_tol = float(a.get("overall_tolerance_points", tol * 100)) / 100.0
        if overall < base_overall - overall_tol:
            failures.append(f"overall: acc {overall * 100:.1f}% < baseline {base_overall * 100:.1f}% "
                            f"- {overall_tol * 100:.1f}pt")
        flipped = [r["id"] for r in results
                   if not r.get("passed") and baseline.get("per_task", {}).get(r["id"], 1.0) >= 0.999]
        verdict = {"passed": not failures, "overall_acc": overall, "baseline_overall": base_overall,
                   "categories": categories, "failures": failures, "flipped": flipped,
                   "tolerance_pt": tol * 100}
        (logs / "accuracy.json").write_text(json.dumps(verdict, indent=2))
        if failures:
            verdict["reason"] = ("accuracy gate failed: " + "; ".join(failures[:4])
                                 + (f"; flipped stock-solved tasks: {', '.join(flipped[:8])}" if flipped else ""))
        else:
            verdict["reason"] = (f"accuracy within tolerance on all {len(categories)} categories "
                                 f"(overall {overall * 100:.1f}% vs baseline {base_overall * 100:.1f}%, "
                                 f"{len(flipped)} stock-solved task(s) flipped)")
        return verdict

    # --------------------------------------------------------------- profile

    def _profile(self, w, plan, spec_of):
        a = self.args
        timeout = float(a.get("profile_timeout", 900))
        by, errors, done = {}, [], set()
        for (scen, _idx, entry, _r, is_scored) in plan:
            if not is_scored or scen.name in done:
                continue
            done.add(scen.name)
            n1, n2 = self._profile_lengths(scen)
            try:
                by[scen.name] = w.profile(spec_of(scen, entry), n1, n2, timeout)
            except Exception as exc:
                errors.append(f"{scen.name}: {type(exc).__name__}: {str(exc)[:300]}")
                if isinstance(exc, _EngineWedge) or w.proc.poll() is not None:
                    errors.append("profiling stopped: engine stuck or gone")
                    break
        return {"by_scenario": by, "errors": errors}

    def _profile_lengths(self, scen):
        m = max(1, int(scen.max_new_tokens))
        n2 = max(2, min(m, int(self.args.get("profile_n2", 256))))
        n1 = max(1, min(int(self.args.get("profile_n1", 8)), max(1, n2 // 4)))
        return n1, n2

    def _profile_meta(self, prof, scored, all_times):
        by = prof.get("by_scenario") or {}
        errors = list(prof.get("errors") or [])
        scenarios, legacy = {}, {}
        for s in scored:
            p = by.get(s.name) or {}
            step = p.get("per_step") or {}
            if not step.get("device_s"):
                continue
            per_tok = float(step["device_s"])
            fixed = float(p.get("fixed_device_s") or 0.0)
            wall = statistics.median(all_times(s.name) or [0.0])
            raw = fixed + s.max_new_tokens * per_tok
            device = min(raw, wall) if wall > 0 else raw
            over = (raw / wall - 1.0) if wall > 0 else 0.0
            overshot = over > 0.01
            scenarios[s.name] = {"wall_s": wall, "device_s": device,
                                 "idle_frac": (None if overshot or wall <= 0 else max(0.0, 1.0 - device / wall)),
                                 "decode_us_per_token": per_tok * 1e6,
                                 "kernels_per_token": float(step.get("launches") or 0.0)}
            legacy[s.name] = {"device_s": per_tok, "fixed_device_s": fixed,
                              "launches": float(step.get("launches") or 0.0)}
        ref = self.args.get("profile_reference") or (scored[0].name if scored else "")
        if ref not in by or not by[ref].get("per_kernel"):
            ref = next((n for n in by if by[n].get("per_kernel")), ref)
        rp = by.get(ref) or {}
        return {"profile_by_scenario": legacy,
                "diagnostics": {"profile": {"tool": "torch.profiler", "reference": ref,
                                            "scenarios": scenarios, "per_kernel": rp.get("per_kernel") or [],
                                            "error": "; ".join(errors)[:1000]},
                                "two_point": {"per_kernel": rp.get("per_kernel") or [],
                                              "per_step": rp.get("per_step") or {}}}}

    # -------------------------------------------------------- reference times

    def _reference_times(self, scored, offspec, engine_cfg_path, workload, spec_of,
                         req_timeout, load_timeout, logs, plan=None):
        if self.args.get("ref_timing", "per_eval") == "per_eval" and plan:
            with _Worker("ref", self.codebase_path, engine_cfg_path,
                         logs / "ref_stderr.log", load_timeout, self._worker_python()) as w:
                res = time_plan(lambda spec: w.gen(spec, req_timeout),
                                [(s, i, e, r) for (s, i, e, r, _) in plan], spec_of)
            return ({f"{n}:{i}": statistics.median(ts) for (n, i), ts in res["times"].items()},
                    {"source": "measured_this_eval", "age_s": 0.0, "measured_at": time.time()})
        raise RuntimeError("ref_timing=ttl not implemented in the quality grader; use per_eval")

    # ------------------------------------------------------------- reporting

    @staticmethod
    def _fingerprint(overlay, kernel_used=False):
        parts = []
        if overlay:
            parts.append(f"{len(overlay)} module(s): " + ", ".join(overlay[:8]))
        if kernel_used:
            parts.append("a candidate CUDA library was built/loaded")
        if not parts:
            return {"verdict": "identical", "detail": "overlay empty, no kernel library loaded",
                    "scenario": "overlay"}
        return {"verdict": "differs", "detail": "; ".join(parts), "scenario": "overlay"}

    @staticmethod
    def _feedback(per_scenario, per_entry, off_speedups, cand_times, ref_times, ref_meta,
                  overlay, verdict):
        gate = (f"accuracy gate: overall {verdict['overall_acc'] * 100:.1f}% "
                f"(baseline {verdict['baseline_overall'] * 100:.1f}%), "
                f"{len(verdict['flipped'])} stock-solved task(s) flipped, "
                f"tolerance {verdict['tolerance_pt']:.1f}pt/category.")
        bs = verdict.get("bench_sample") or {}
        if bs.get("mode") == "sample":
            gate += (f" math gated on a random {bs['math_drawn']}/{bs['math_pool']} subset "
                     f"this eval (redrawn per grade; other categories full).")
        lines = [gate, f"stock timing: {ref_meta.get('source')}", ""]
        for cat, d in verdict["categories"].items():
            lines.append(f"  acc {cat}: {d['cand_acc'] * 100:.1f}% vs {d['baseline_acc'] * 100:.1f}% "
                         f"({d['delta_pt']:+.1f}pt, n={d['n']})")
        lines.append("")

        def line(name, sp):
            ents = per_entry.get(name, {})
            ts = [t for (s, _i), v in cand_times.items() if s == name for t in v]
            spread = (max(ents.values()) - min(ents.values())) if len(ents) > 1 else 0.0
            return (f"  {name}: {sp:.3f}x over {len(ents)} prompt(s) "
                    f"(per-prompt {', '.join(f'{x:.3f}' for x in ents.values())}; "
                    f"spread {spread * 100:.1f}pts; median {statistics.median(ts):.3f}s)")

        for name, sp in per_scenario.items():
            lines.append(line(name, sp))
        if off_speedups:
            lines.append("")
            lines.append("off-spec (must not regress):")
            for name, sp in off_speedups.items():
                lines.append(line(name, sp))
        lines.append("")
        lines.append(f"overlay: {len(overlay)} module(s)" + (f" — {', '.join(overlay[:6])}" if overlay else " (none)"))
        return "\n".join(lines)
