"""The tier-3 accuracy gate's pure logic and execution grading (qwen_cpp_llama).

No engine: what is pinned here is the arithmetic the gate uses, the per-family
grading, and the invariants the frozen suite relies on. The engine-driving half
lives in _worker.py / grader.py and is exercised by a --check run.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples/qwen_cpp_llama/grader/src"))

from qwen_cpp_llama_grader import execgrade as X  # noqa: E402
from qwen_cpp_llama_grader import quality as Q  # noqa: E402


# --- metrics ---------------------------------------------------------------

def test_zero_drop_on_the_stock_correct_subset():
    assert Q.accuracy_drop([True] * 10, [True] * 10) == 0.0


def test_relative_drop_is_fraction_lost_when_base_is_one():
    assert Q.accuracy_drop([True] * 100, [True] * 97 + [False] * 3, "relative") == pytest.approx(0.03)
    assert Q.accuracy_drop([True] * 100, [True] * 97 + [False] * 3, "points") == pytest.approx(0.03)


def test_modes_differ_when_base_not_one():
    ref = [True] * 50 + [False] * 50
    cand = [True] * 45 + [False] * 55
    assert Q.accuracy_drop(ref, cand, "points") == pytest.approx(0.05)
    assert Q.accuracy_drop(ref, cand, "relative") == pytest.approx(0.10)


def test_better_candidate_is_negative_not_violation():
    assert Q.accuracy_drop([True] * 9 + [False], [True] * 10) < 0


def test_zero_base_does_not_divide_by_zero():
    assert Q.accuracy_drop([False] * 10, [False] * 10) == 0.0
    assert Q.accuracy_drop([], []) == 0.0


def test_flips_reported_both_directions_never_netted():
    fc = Q.flip_counts([True, True, False, False], [False, True, True, False])
    assert fc == {"b_ref_right_cand_wrong": 1, "c_ref_wrong_cand_right": 1}


def test_metric_names_resolve():
    for name in ("accuracy_drop", "accuracy_drop_secondary"):
        assert callable(Q.METRICS[name])


def test_split_stable_under_growth_and_is_partition():
    first = [f"q-{i}" for i in range(200)]
    ga, ha = Q.split_ids(first, 0.2, seed=7)
    gb, hb = Q.split_ids(first + ["q-extra"], 0.2, seed=7)
    assert set(ga) <= set(gb) and set(ha) <= set(hb)
    assert set(ga) | set(ha) == set(first) and not set(ga) & set(ha)
    assert 0.1 < len(ha) / len(first) < 0.3


# --- math grading ----------------------------------------------------------

def test_extract_number_prefers_marker():
    assert Q.extract_number("blah 7 then 12\n#### 42") == "42"
    assert Q.extract_number("the total is 1,234 dollars.") == "1234"
    assert Q.extract_number("no digits") is None


def test_numbers_equal():
    assert Q.numbers_equal("42", "42.0")
    assert not Q.numbers_equal(None, "42")
    assert not Q.numbers_equal("41", "42")


def test_math_equal_symbolic_fraction():
    assert Q.math_equal("1/2", "0.5")
    assert Q.math_equal("0.5", "1/2")


def test_truncate_at_first_stop():
    assert Q.truncate_at_stops("answer 42\n\nQuestion: next", ["\n\nQuestion:"]) == "answer 42"


def test_grade_gen_num():
    assert Q.grade_gen_num("12+7=19\n#### 19", "19")[1]
    assert not Q.grade_gen_num("#### 18", "19")[1]


# --- agent / jobbench ------------------------------------------------------

def test_toolcall_match_and_mismatch():
    g = {"name": "get_weather", "arguments": {"city": "Paris"}}
    assert X.grade_toolcall('{"name":"get_weather","arguments":{"city":"Paris"}}', g)[0]
    assert not X.grade_toolcall('{"name":"get_weather","arguments":{"city":"London"}}', g)[0]
    assert not X.grade_toolcall('{"name":"search_web","arguments":{"query":"x"}}', g)[0]
    assert not X.grade_toolcall("I cannot help with that.", g)[0]


def test_rubric_objective_checks():
    g = {"checks": [{"type": "number", "value": "42"}]}
    assert X.grade_rubric("The total is 42 dollars.", g)[0]
    assert not X.grade_rubric("The total is 41 dollars.", g)[0]
    g2 = {"checks": [{"type": "contains", "value": "March 5"}, {"type": "contains", "value": "10:00"}], "min_pass": 2}
    assert X.grade_rubric("Meeting March 5 at 10:00.", g2)[0]
    assert not X.grade_rubric("Meeting March 5 at 11:00.", g2)[0]


# --- execution grading (coding / swe / terminal) ---------------------------

def test_grade_code_correct_and_wrong():
    g = {"entry": "add", "tests": "assert add(2,3)==5\nassert add(-1,1)==0"}
    assert X.grade_code("def add(a,b):\n    return a+b\n", g)[0]
    assert not X.grade_code("def add(a,b):\n    return a-b\n", g)[0]


def test_grade_code_with_prefix():
    g = {"prefix": "def add(a,b):\n", "entry": "add", "tests": "assert add(2,3)==5"}
    assert X.grade_code("    return a+b\n", g)[0]


def test_grade_bash_fixtures_and_checks():
    g = {"fixtures": {"data.txt": "a\nb\nc\n"},
         "checks": "assert open('count.txt').read().strip()=='3'"}
    assert X.grade_bash("wc -l < data.txt > count.txt", g)[0]
    assert not X.grade_bash("echo 99 > count.txt", g)[0]


def test_grade_item_dispatch_unknown_kind():
    with pytest.raises(ValueError):
        X.grade_item({"kind": "nope", "grade": {}}, "x")
