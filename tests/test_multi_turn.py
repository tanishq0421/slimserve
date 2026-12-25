"""Multi-turn: real BFCL conversations and simulated apps, with scripted model replies."""
import json

import pytest

from slimserve.core.config import GenerationOutput, GenerationRequest
from slimserve.evaluation.bfcl_compare import clustered_diff
from slimserve.evaluation.multi_turn import MAX_STEPS, Episode, episodes, load_cases, play


def _out(text, prompt_tokens=0):
    return GenerationOutput(text=text, prompt_tokens=prompt_tokens, completion_tokens=0,
                            latency_ms=0.0)


def _call(call):
    return f"<tool_call>\n{json.dumps(call)}\n</tool_call>"


class _KeyEngine:
    """Answers each turn from the key, one call at a time, dropping call number ``skip``."""

    def __init__(self, eps, skip=None):
        self.eps, self.skip = eps, skip

    def generate_batch(self, requests):
        active = [e for e in self.eps if e.outcome is None]
        assert len(active) == len(requests)
        replies = []
        for e in active:
            key = [c for i, c in enumerate(e.key[e.turn]) if i != self.skip]
            text = _call(e.gold.parse_key(key[e.steps])) if e.steps < len(key) else "Done."
            replies.append(_out(text))
        return replies


@pytest.fixture
def episode():
    case, key = load_cases()[0]            # make a folder, move a file in, grep, sort, diff
    return Episode(case, key, 0, len(key))


@pytest.mark.parametrize("mode,count", [("conversation", 200), ("turn", 731)])
def test_answer_key_is_always_right(mode, count):
    eps = episodes(mode)
    play(_KeyEngine(eps), eps)
    assert [e.outcome for e in eps] == ["ok"] * count


def test_skipping_the_first_call_fails_most_turns():
    eps = episodes("turn")[:100]
    play(_KeyEngine(eps, skip=0), eps)
    assert sum(e.outcome == "ok" for e in eps) < 10


def test_no_call_and_untagged_json_end_the_turn(episode):
    episode.step(_out('I would call {"name": "ls", "arguments": {}}'))
    assert episode.outcome == "no_call"


def test_tool_errors_go_back_to_the_model(episode):
    episode.step(_out(_call({"name": "nope", "arguments": {}})))
    episode.step(_out(_call({"name": "cd", "arguments": {"wrong": 1}})))
    assert episode.outcome is None
    assert all(m["content"].startswith("Error during execution")
               for m in episode.messages if m["role"] == "tool")


def test_endless_calls_and_long_chats_are_stopped(episode):
    for _ in range(MAX_STEPS + 1):
        episode.step(_out(_call({"name": "pwd", "arguments": {}})))
    assert episode.outcome == "step_limit"
    case, key = load_cases()[0]
    long = Episode(case, key, 0, len(key))
    long.step(_out(_call({"name": "pwd", "arguments": {}}), prompt_tokens=32000))
    assert long.outcome == "too_long"


def test_request_uses_history_only_when_given():
    assert GenerationRequest(prompt="hi").chat() == [{"role": "user", "content": "hi"}]
    history = ({"role": "user", "content": "a"}, {"role": "assistant", "content": "b"})
    assert GenerationRequest(prompt="", messages=history).chat() == list(history)


def test_interval_resamples_conversations():
    a = [{"id": str(c), "turn": t, "ok": 0} for c in range(20) for t in range(3)]
    b = [{**r, "ok": int(int(r["id"]) < 10)} for r in a]
    d = clustered_diff(a, b)
    assert d["diff"] == 0.5
    assert 0.2 < d["low"] < 0.5 < d["high"] < 0.8
    with pytest.raises(ValueError):
        clustered_diff(a, b[:-1])
