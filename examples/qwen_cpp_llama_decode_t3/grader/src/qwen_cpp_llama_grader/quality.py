"""The tier-3 accuracy gate: frozen questions, frozen reference, shared grading.

Tier 3 lets a candidate change its output, so "is it still as good?" stops being
a token comparison and becomes a measurement on a benchmark. This module is the
one place that says what that measurement is, imported by both sides of it:

  * ``tools/make_acc_quality_suite.py`` renders prompts once, runs the stock
    reference engine, and freezes the questions it answers correctly;
  * the grader replays those exact prompts against a candidate and compares.

**The frozen file holds fully rendered, already-tokenized prompts.** The engine
under test takes token ids, so the suite stores ``prompt_ids`` computed once at
build time with the model's own tokenizer. The grader never re-renders or
re-tokenizes: a one-character drift in a few-shot separator would change every
answer and look like a real regression. Replay removes that class of bug.

**Only questions stock answers correctly are gated.** On that subset
``acc_ref == 1.0`` by construction, so a relative budget reads as "at most this
fraction of the questions stock gets right may be lost", and a zero budget is
"do not lose a single one". A question stock gets wrong carries no signal about
a candidate, so it is screened out at build time. This is the same philosophy as
the lingbot_va_quality success-rate gate: measure the TRUE metric on the
sensitive subset, not a tensor proxy.

**Determinism.** Unlike the vLLM sibling (continuous batching moves the last
bits of a long greedy chain), this CPU engine is deterministic: fixed batch
membership, per-sequence KV, single thread, greedy argmax -- a sequence's logits
depend only on its own history. Stock reproduces its own answers run to run
(verified at build time by a self-consistency pass), so a generation-based
zero-drop gate is achievable here. The build keeps only self-consistent items.

Six families, chosen to span what a 0.5B base model can support a gate on:

``math``      GSM8K / MATH numeric answers, greedy CoT, last-number extraction.
``coding``    HumanEval / MBPP function completion, graded by executing tests.
``agent``     single-turn tool-call emission (BFCL-style), structural match.
``terminal``  terminal-bench-style single-shot bash, graded by execution.
``swe``       QuixBugs / function-level bug fixes, graded by executing tests.
``jobbench``  JobBench-easy deliverables, graded by objective rubric checks.

Nothing here imports the engine at module level. Execution-based grading lives
in ``execgrade.py``; this module is pure logic plus the suite on disk.
"""
from __future__ import annotations

import hashlib
import json
import re
import string
from pathlib import Path

SCHEMA_VERSION = 1

FAMILIES = ("math", "coding", "agent", "terminal", "swe", "jobbench")

# --------------------------------------------------------------------------
# Metrics: what `DistanceSpec.name` resolves against.
#
# The framework deliberately does not know what these mean (speccomp/tiers.py):
# a tier-3 task names a metric and its grader resolves it here. Each takes the
# reference and candidate per-question correctness and returns a number the
# contract's budget is compared against.
# --------------------------------------------------------------------------


def accuracy_drop(ref_correct: list[bool], cand_correct: list[bool],
                  mode: str = "relative") -> float:
    """How much accuracy was lost, as the budget reads it.

    ``relative`` is a fraction of the reference's own accuracy -- on the
    stock-correct subset, where acc_ref is 1.0 by construction, that is just the
    fraction of questions lost. ``points`` is the absolute difference. Negative
    means the candidate did better, which is not a violation.
    """
    n = len(ref_correct)
    if n == 0:
        return 0.0
    acc_ref = sum(ref_correct) / n
    acc_cand = sum(cand_correct) / n
    if mode == "points":
        return acc_ref - acc_cand
    if acc_ref == 0:
        return 0.0
    return (acc_ref - acc_cand) / acc_ref


def flip_counts(ref_correct: list[bool], cand_correct: list[bool]) -> dict:
    """b = reference right and candidate wrong; c = the other way.

    Reported separately and never netted: a candidate that flips 40 questions
    each way for a net of zero is not the same object as one that flips none.
    """
    b = sum(1 for r, c in zip(ref_correct, cand_correct) if r and not c)
    c = sum(1 for r, cc in zip(ref_correct, cand_correct) if not r and cc)
    return {"b_ref_right_cand_wrong": b, "c_ref_wrong_cand_right": c}


#: ``DistanceSpec.name`` resolves here. ``accuracy_drop_secondary`` is the same
#: function under a second name: a contract may not declare one name twice, but
#: it routinely wants the gated core and a reported-only set measured the same way.
METRICS = {
    "accuracy_drop": accuracy_drop,
    "accuracy_drop_secondary": accuracy_drop,
}


def split_ids(ids: list[str], holdout_frac: float, seed: int) -> tuple[list[str], list[str]]:
    """Deterministic gate/holdout split, hashed rather than shuffled.

    Adding a question to the suite must not reshuffle every other question's
    side of the split, which would make two builds of the suite incomparable.
    """
    gate, hold = [], []
    for qid in ids:
        h = int(hashlib.sha256(f"{seed}:{qid}".encode()).hexdigest()[:8], 16)
        (hold if (h % 10_000) / 10_000.0 < holdout_frac else gate).append(qid)
    return gate, hold


# --------------------------------------------------------------------------
# Answer extraction and text grading (math / jobbench / shared)
# --------------------------------------------------------------------------

_NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


def extract_number(text: str) -> str | None:
    """The answer a CoT generation ends on.

    ``####`` is the marker the GSM8K few-shot exemplars use; everything after the
    last one is the answer. A model that does not emit the marker falls back to
    the last number anywhere in the text (the usual flexible-extract reading).
    """
    if "####" in text:
        text = text.split("####")[-1]
    found = _NUMBER.findall(text)
    if not found:
        return None
    return found[-1].replace(",", "").rstrip(".")


def numbers_equal(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-6
    except ValueError:
        return pred == gold


def math_equal(pred: str | None, gold: str) -> bool:
    """Numeric equality, falling back to symbolic for MATH-style expressions.

    GSM8K answers are plain numbers; MATH answers can be fractions, radicals or
    expressions (``\\frac{1}{2}``, ``\\sqrt{2}``). Try numeric first, then a
    conservative sympy parse of both sides. Anything that does not parse cleanly
    is wrong -- the gate must not credit an answer it cannot verify.
    """
    if pred is None:
        return False
    if numbers_equal(pred, gold):
        return True
    try:
        import sympy as sp
        from sympy.parsing.latex import parse_latex  # noqa: F401  (optional)
    except Exception:
        sp = None
    if sp is None:
        return False
    for cleaner in (_strip_latex,):
        p, g = cleaner(pred), cleaner(gold)
        try:
            pe = sp.sympify(p, rational=True)
            ge = sp.sympify(g, rational=True)
            if sp.simplify(pe - ge) == 0:
                return True
        except Exception:
            continue
    return False


def _strip_latex(s: str) -> str:
    s = s.strip().strip("$")
    s = s.replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)", s)
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\pi", "pi")
    s = s.replace("{", "(").replace("}", ")").replace("\\", "")
    return s


def normalise_text(s: str) -> str:
    s = s.lower().strip()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def truncate_at_stops(text: str, stops: list[str]) -> str:
    """Cut a generation at the first stop string (vLLM ``stop`` semantics).

    The engine generates a fixed token budget; a few-shot CoT model may run on
    into the next question. Grading the answer means grading up to the first
    stop, exactly where vLLM would have halted.
    """
    cut = len(text)
    for s in stops or []:
        i = text.find(s)
        if i != -1:
            cut = min(cut, i)
    return text[:cut]


def extract_code(text: str) -> str:
    """The first fenced code block, or the whole text if there is no fence.

    A completion model asked to finish a function usually emits bare code; an
    instruct-style answer may wrap it in ```python ... ```. Take the fence body
    when present, else the raw text.
    """
    m = re.search(r"```(?:python|py|bash|sh|json)?\s*\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1)
    m = re.search(r"```(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1)
    return text


def grade_gen_num(text: str, gold: str, stops: list[str] | None = None,
                  symbolic: bool = False) -> tuple[str | None, bool]:
    text = truncate_at_stops(text, stops or [])
    pred = extract_number(text)
    ok = math_equal(pred, gold) if symbolic else numbers_equal(pred, gold)
    return pred, ok


def extract_boxed(text: str) -> str | None:
    """The last ``\\boxed{...}`` content (balanced braces). MATH answers are
    expressions, not bare numbers, so the marker is the box rather than ####."""
    idx = text.rfind("\\boxed")
    if idx == -1:
        return None
    i = text.find("{", idx)
    if i == -1:
        return None
    depth = 0; start = i + 1
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[start:j]
    return None


def grade_gen_math(text: str, gold: str, stops: list[str] | None = None) -> tuple[str | None, bool]:
    """MATH (competition) grading: extract the boxed answer, symbolic-equivalence
    against the gold box. Falls back to the last number if no box is present."""
    text = truncate_at_stops(text, stops or [])
    pred = extract_boxed(text)
    if pred is None:
        pred = extract_number(text)
    return pred, math_equal(pred, gold)


# --------------------------------------------------------------------------
# The frozen suite on disk
# --------------------------------------------------------------------------


def suite_dir(private_dir: Path) -> Path:
    return Path(private_dir) / "taskdata" / "quality"


def write_suite(out: Path, meta: dict, items: list[dict]) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    p = out / "suite.json"
    p.write_text(json.dumps({"schema": SCHEMA_VERSION, "meta": meta, "items": items},
                            ensure_ascii=False), encoding="utf-8")
    return p


def read_suite(out: Path) -> dict:
    d = json.loads((Path(out) / "suite.json").read_text(encoding="utf-8"))
    if d.get("schema") != SCHEMA_VERSION:
        raise ValueError(f"quality suite schema {d.get('schema')}, "
                         f"this code speaks {SCHEMA_VERSION}")
    return d


def read_splits(out: Path) -> dict:
    p = Path(out) / "splits.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
