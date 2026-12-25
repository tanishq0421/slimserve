"""CPU tests for the teacher-uncertainty measurement — tiny tensors, no model."""
import json
import math

import torch

from slimserve.evaluation.parse import parse_tool_calls
from slimserve.evaluation.teacher_entropy import (
    load_checkpoint,
    render_calls,
    summarize,
    token_roles,
    token_uncertainty,
)

CALLS = [{"name": "get_weather", "arguments": {"city": "Delhi"}},
         {"name": "get_time", "arguments": {"tz": "IST"}}]


def test_render_calls_round_trips_and_spans_point_at_the_right_text():
    text, spans = render_calls(CALLS)
    assert parse_tool_calls(text) == CALLS
    assert [(role, text[s:e]) for s, e, role in spans] == [
        ("name", "get_weather"), ("args", json.dumps({"city": "Delhi"})),
        ("stop", "\n"),
        ("name", "get_time"), ("args", json.dumps({"tz": "IST"})),
    ]


def test_token_roles_uses_overlap():
    spans = [(5, 8, "name"), (10, 12, "args")]
    offsets = [(0, 5), (4, 6), (6, 8), (8, 10), (10, 11), (11, 14)]
    assert token_roles(offsets, spans) == [
        "syntax", "name", "name", "syntax", "args", "args"]


def test_uncertainty_of_uniform_and_one_hot():
    logits = torch.zeros(2, 100)
    logits[1, 3] = 1000.0
    out = token_uncertainty(logits, top_k=50)
    assert math.isclose(out["entropy"][0], math.log(100), rel_tol=1e-4)
    assert math.isclose(out["entropy_kd"][0], math.log(50), rel_tol=1e-4)
    assert out["entropy"][1] == 0 and out["entropy_kd"][1] == 0
    assert out["top1"][1] == 1


def test_summarize_weights_examples_not_tokens():
    def tok(entropy):
        return {"role": "name", "entropy": entropy, "entropy_kd": 0.0, "top1": 1.0}
    rows = summarize([[tok(0.0)] * 9, [tok(1.0)]])
    assert [r["role"] for r in rows] == ["name"]
    assert rows[0]["entropy"] == 0.5
    assert rows[0]["tokens"] == 10


def test_checkpoint_drops_a_half_written_line_and_other_teachers(tmp_path):
    path = tmp_path / "c.jsonl"
    assert load_checkpoint(str(path), "7b") == {}
    good = json.dumps({"teacher": "7b", "kind": "single", "example": 0, "tokens": [{"a": 1}]})
    other = json.dumps({"teacher": "0.5b", "kind": "single", "example": 1, "tokens": []})
    path.write_text(f"{good}\n{other}\n{good[:20]}")
    assert load_checkpoint(str(path), "7b") == {("single", 0): [{"a": 1}]}
    assert path.read_text() == f"{good}\n{other}\n"         # ready to append to
