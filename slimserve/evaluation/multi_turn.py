"""BFCL multi-turn: the model calls tools, reads what they return, and calls again.

Each conversation runs against BFCL's simulated apps (file system, travel booking, ...).
After every user turn the model's app must be in the same state as one driven by the
answer key, and the model must have seen every result the key produces. Two ways to play:

    conversation  the whole conversation; the first wrong turn fails it (BFCL's own rule)
    turn          one turn at a time, with every earlier turn replayed from the answer key

A small model fails most whole conversations, so ``turn`` is where smaller gains show.
"""
from __future__ import annotations

import ast
import copy
import importlib
import inspect
import json
from pathlib import Path

from slimserve.core.config import GenerationOutput, GenerationRequest
from slimserve.core.interfaces import InferenceEngine
from slimserve.evaluation.parse import parse_tool_calls

MODES = ("conversation", "turn")
MAX_STEPS = 20                             # BFCL's limit on calls-then-results rounds per turn
_DATA = Path(__file__).parent / "bfcl_data"
_FILE = "BFCL_v4_multi_turn_base.json"
_APPS = {                                  # class -> module, and the name of its tool docs
    "GorillaFileSystem": "gorilla_file_system",
    "MathAPI": "math_api",
    "MessageAPI": "message_api",
    "TwitterAPI": "posting_api",
    "TicketAPI": "ticket_api",
    "TradingBot": "trading_bot",
    "TravelAPI": "travel_booking",
    "VehicleControlAPI": "vehicle_control",
}


def _read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_cases() -> list[tuple[dict, list[list[str]]]]:
    """(conversation, answer key per turn)."""
    answers = {a["id"]: a["ground_truth"] for a in _read_jsonl(_DATA / "possible_answer" / _FILE)}
    return [(case, answers[case["id"]]) for case in _read_jsonl(_DATA / _FILE)]


def tools_for(case: dict) -> tuple[dict, ...]:
    return tuple({"type": "function", "function": doc}
                 for app in case["involved_classes"]
                 for doc in _read_jsonl(_DATA / "multi_turn_func_doc" / f"{_APPS[app]}.json"))


class World:
    """One private copy of a conversation's apps."""

    def __init__(self, case: dict) -> None:
        self.apps: dict[str, object] = {}
        self.methods: dict[str, object] = {}
        for name in case["involved_classes"]:
            module = importlib.import_module(f"slimserve.evaluation.bfcl_apis.{_APPS[name]}")
            app = getattr(module, name)()
            if name != "MathAPI":          # the only app without state
                app._load_scenario(copy.deepcopy(case["initial_config"].get(name, {})),
                                   long_context=False)
            self.apps[name] = app
            self.methods.update((n, m) for n, m in inspect.getmembers(app, inspect.ismethod)
                                if not n.startswith("_"))

    def call(self, name: str, arguments: dict) -> str:
        """Run one tool. Errors come back as text, so the model can react to them."""
        try:
            if name not in self.methods:
                raise NameError(f"name '{name}' is not defined")
            result = self.methods[name](**arguments)
        except Exception as e:
            return f"Error during execution: {e}"
        if isinstance(result, dict):
            try:
                return json.dumps(result)
            except TypeError:
                return str(result)
        return str(result)

    def parse_key(self, call: str) -> dict:
        """'sort("a.txt")' from the answer key -> {"name", "arguments"}."""
        node = ast.parse(call, mode="eval").body
        bound = inspect.signature(self.methods[node.func.id]).bind(
            *[ast.literal_eval(a) for a in node.args],
            **{k.arg: ast.literal_eval(k.value) for k in node.keywords})
        return {"name": node.func.id, "arguments": dict(bound.arguments)}

    def same_state(self, other: World) -> bool:
        return all(getattr(self.apps[name], attr) == value
                   for name, app in other.apps.items()
                   for attr, value in vars(app).items() if not attr.startswith("_"))


def _missing(expected: list[str], seen: list[str]) -> bool:
    left = list(seen)
    for item in expected:
        if item not in left:
            return True
        left.remove(item)
    return False


class Episode:
    """Plays turns [start, stop) of one conversation; ``outcome`` is None until it ends."""

    def __init__(self, case: dict, key: list[list[str]], start: int, stop: int,
                 max_tokens: int = 1024, max_context: int = 32768) -> None:
        self.case, self.key, self.start, self.stop = case, key, start, stop
        self.max_tokens, self.max_context = max_tokens, max_context
        self.tools = tools_for(case)
        self.model, self.gold = World(case), World(case)
        self.messages: list[dict] = []
        self.results: list[str] = []       # everything the model has seen its tools return
        self.outcome: str | None = None
        self.total_steps = 0
        for turn in range(start):          # earlier turns, played from the answer key
            self.messages += case["question"][turn]
            for call in key[turn]:
                call = self.gold.parse_key(call)
                self.gold.call(**call)
                self._run([call])
            self.messages.append({"role": "assistant", "content": "Done."})
        self._begin(start)

    def _begin(self, turn: int) -> None:
        self.turn, self.steps = turn, 0
        self.messages += self.case["question"][turn]

    def _run(self, calls: list[dict]) -> int:
        """Execute calls and add them and their results to the chat. Returns result length."""
        self.messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": c} for c in calls]})
        results = [self.model.call(c["name"], c["arguments"]) for c in calls]
        self.messages += [{"role": "tool", "name": c["name"], "content": r}
                          for c, r in zip(calls, results)]
        self.results += results
        return sum(len(r.encode()) for r in results)

    def request(self) -> GenerationRequest:
        return GenerationRequest(prompt="", messages=tuple(self.messages), tools=self.tools,
                                 max_tokens=self.max_tokens)

    def step(self, out: GenerationOutput) -> None:
        # Only tagged calls count here: a closing answer may quote JSON without calling.
        calls = parse_tool_calls(out.text) if "<tool_call>" in out.text else []
        if not calls:                      # no more calls = the model says the turn is done
            self.messages.append({"role": "assistant", "content": out.text})
            self._end_turn()
            return
        added = self._run(calls)
        self.steps += 1
        self.total_steps += 1
        if self.steps > MAX_STEPS:
            self.outcome = "step_limit"
        # a token is at least one byte, so this can't underestimate the next prompt
        elif (out.prompt_tokens + out.completion_tokens + added + 64 * len(calls)
              + self.max_tokens > self.max_context):
            self.outcome = "too_long"

    def _end_turn(self) -> None:
        expected = [self.gold.call(**self.gold.parse_key(c)) for c in self.key[self.turn]]
        if expected:                       # BFCL doesn't check turns with an empty key
            if not self.steps:
                self.outcome = "no_call"
            elif not self.model.same_state(self.gold):
                self.outcome = "wrong_state"
            elif _missing(expected, self.results):
                self.outcome = "missing_result"
        if self.outcome is None:
            if self.turn + 1 == self.stop:
                self.outcome = "ok"
            else:
                self._begin(self.turn + 1)

    def row(self) -> dict:
        """``turn`` is the first one played, ``last_turn`` the one it ended on."""
        return {"id": self.case["id"], "turn": self.start, "last_turn": self.turn,
                "turns": len(self.key), "gold_calls": sum(map(len, self.key[self.start:self.stop])),
                "steps": self.total_steps, "ok": int(self.outcome == "ok"),
                "outcome": self.outcome}


def episodes(mode: str, **kwargs) -> list[Episode]:
    cases = load_cases()
    if mode == "conversation":
        return [Episode(case, key, 0, len(key), **kwargs) for case, key in cases]
    return [Episode(case, key, t, t + 1, **kwargs)
            for case, key in cases for t in range(len(key)) if key[t]]


def play(engine: InferenceEngine, eps: list[Episode]) -> None:
    """Advance every unfinished episode one model reply at a time, as one batch."""
    while active := [e for e in eps if e.outcome is None]:
        for episode, out in zip(active, engine.generate_batch([e.request() for e in active])):
            episode.step(out)
        print(f"  {len(eps) - sum(e.outcome is None for e in eps)}/{len(eps)} finished",
              flush=True)
