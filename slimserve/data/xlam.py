"""Load and slice Salesforce xLAM-function-calling-60k for training.

The evaluator scores on the LAST `EVAL_HELDOUT` single-call examples, so training
draws from the FRONT of the dataset — the two never overlap, so there's no leakage
(training on your eval set would inflate the numbers).
"""
from __future__ import annotations

import json

DATASET = "Salesforce/xlam-function-calling-60k"
EVAL_HELDOUT = 200   # must match the evaluator's held-out tail


def training_examples(num: int, split: str = "train",
                      start: int = 0) -> list[tuple[str, list, dict]]:
    """Single-tool-call examples from the FRONT of the dataset.

    Returns a list of (query, tools, gold_answer). Stops before the held-out eval
    tail so training and evaluation never share examples. ``start`` skips the first
    ``start`` collected examples, so two workers can take disjoint shards
    (start=0 and start=num) to split a build across both GPUs without overlap.
    """
    from datasets import load_dataset

    ds = load_dataset(DATASET, split=split)
    usable = len(ds) - EVAL_HELDOUT            # never touch the eval tail
    out: list[tuple[str, list, dict]] = []
    for i in range(usable):
        row = ds[i]
        try:
            tools = json.loads(row["tools"])
            answers = json.loads(row["answers"])
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
        if len(answers) != 1:                  # keep the target clean: one call
            continue
        out.append((row["query"], tools, answers[0]))
        if len(out) >= start + num:
            break
    return out[start:start + num]


def call_examples(num: int, parallel: bool,
                  split: str = "train") -> list[tuple[str, list, list[dict]]]:
    """(query, tools, gold_answers) from the FRONT of the dataset, single- or parallel-call.

    ``training_examples`` drops every parallel row; this keeps them, so the two kinds
    can be compared.
    """
    from datasets import load_dataset

    ds = load_dataset(DATASET, split=split)
    out: list[tuple[str, list, list[dict]]] = []
    for i in range(len(ds)):
        row = ds[i]
        try:
            tools = json.loads(row["tools"])
            answers = json.loads(row["answers"])
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
        if not answers or (len(answers) > 1) != parallel:
            continue
        out.append((row["query"], tools, answers))
        if len(out) >= num:
            break
    return out


def queries_and_tools(num_queries: int,
                      split: str = "train") -> tuple[list[str], list[dict]]:
    """``num_queries`` distinct queries, plus every distinct tool those rows list."""
    from datasets import load_dataset

    from slimserve.evaluation.parse import xlam_tools_to_openai

    ds = load_dataset(DATASET, split=split)
    queries: dict[str, None] = {}
    tools: dict[str, dict] = {}
    for i in range(len(ds)):
        row = ds[i]
        try:
            row_tools = json.loads(row["tools"])
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
        queries.setdefault(row["query"])
        for tool in row_tools:
            tools.setdefault(tool.get("name", ""), tool)
        if len(queries) >= num_queries:
            break
    return list(queries), xlam_tools_to_openai(list(tools.values()))
