"""Parallel retrain: the mixed training set, and the question-by-question comparison."""
import json

import pytest
from test_bfcl import _gold_output, _MockEngine

from slimserve.data import build
from slimserve.evaluation.bfcl_compare import paired, summarize
from slimserve.evaluation.bfcl_evaluator import BFCLEvaluator, _user_prompt
from slimserve.evaluation.parse import parse_tool_calls

TOOLS = [{"name": "f", "description": "", "parameters": {"x": {"type": "int"}}}]
PARALLEL = ("parallel", "parallel_multiple", "live_parallel", "live_parallel_multiple")


def _item(id, tool_ok, category="parallel", calls=2):
    return {"category": category, "id": id, "tool_ok": tool_ok, "arg_ok": tool_ok,
            "calls": calls, "gold_calls": 2}


def test_mixed_set_keeps_every_parallel_call(tmp_path, monkeypatch):
    call = {"name": "f", "arguments": {"x": 1}}
    monkeypatch.setattr(build, "training_examples", lambda n: [("one", TOOLS, call)] * n)
    monkeypatch.setattr(build, "call_examples",
                        lambda n, parallel: [("many", TOOLS, [call] * 3)] * n)
    out = tmp_path / "mixed.jsonl"
    assert build.build_gold(2, str(out), num_parallel=1) == 3
    targets = [json.loads(line)["target"] for line in out.read_text().splitlines()]
    assert [len(parse_tool_calls(t)) for t in targets] == [1, 1, 3]


@pytest.mark.parametrize("category", PARALLEL)
def test_every_parallel_category_scores_gold_as_right(category):
    ev = BFCLEvaluator(categories=(category,))
    pairs = ev._load(category)
    by_prompt = {_user_prompt(c["question"]): _gold_output(gt) for c, gt in pairs}
    assert ev.evaluate(_MockEngine(by_prompt))["tool_acc"] > 0.95
    assert len(ev.items) == len(pairs)


def test_summary_pools_groups_and_counts_missing_calls():
    items = [_item("a", 1), _item("b", 0, "live_parallel", calls=1), _item("c", 1, "simple")]
    rows = {r["category"]: r for r in summarize(items)}
    assert rows["ALL parallel"]["n"] == 2
    assert rows["ALL parallel"]["tool_acc"] == 0.5
    assert rows["ALL parallel"]["too_few"] == 0.5
    assert rows["ALL single"]["n"] == 1


def test_paired_counts_only_disagreements():
    a = [_item(str(i), 1) for i in range(10)]
    b = [_item(str(i), int(i >= 6)) for i in range(10)]      # b misses the first 6
    r = paired(a, b, "parallel", "tool_ok")
    assert (r["only_a"], r["only_b"]) == (6, 0)
    assert r["p"] == round(2 / 2 ** 6, 4)
    assert paired(a, a, "parallel", "tool_ok")["p"] == 1.0


def test_paired_refuses_different_questions():
    with pytest.raises(ValueError):
        paired([_item("a", 1)], [_item("b", 1)], "parallel", "tool_ok")
