"""Compare models on the same BFCL questions, one question at a time.

Two models a couple of points apart on 200 questions differ by a handful of answers.
Pairing them question by question shows how many each one gets right that the other
misses, which says far more than the gap between two averages.
"""
from __future__ import annotations

from math import comb

GROUPS = {
    "single": ("simple", "multiple"),
    "parallel": ("parallel", "parallel_multiple", "live_parallel", "live_parallel_multiple"),
}


def summarize(items: list[dict]) -> list[dict]:
    """Accuracy per category, then pooled into single-call and parallel-call questions.

    ``too_few`` / ``too_many`` = share of answers with the wrong number of calls.
    """
    categories = {c: (c,) for c in dict.fromkeys(r["category"] for r in items)}
    rows = []
    for name, members in {**categories, **{f"ALL {g}": m for g, m in GROUPS.items()}}.items():
        picked = [r for r in items if r["category"] in members]
        if not picked:
            continue
        n = len(picked)
        rows.append({
            "category": name,
            "n": n,
            "tool_acc": round(sum(r["tool_ok"] for r in picked) / n, 4),
            "arg_acc": round(sum(r["arg_ok"] for r in picked) / n, 4),
            "too_few": round(sum(r["calls"] < r["gold_calls"] for r in picked) / n, 4),
            "too_many": round(sum(r["calls"] > r["gold_calls"] for r in picked) / n, 4),
        })
    return rows


def paired(a: list[dict], b: list[dict], group: str, metric: str) -> dict:
    """Questions only ``a`` or only ``b`` gets right, with an exact McNemar p-value."""
    right_a = {r["id"]: r[metric] for r in a if r["category"] in GROUPS[group]}
    right_b = {r["id"]: r[metric] for r in b if r["category"] in GROUPS[group]}
    if right_a.keys() != right_b.keys():
        raise ValueError(f"the two runs answered different {group} questions")
    only_a = sum(right_a[i] > right_b[i] for i in right_a)
    only_b = sum(right_b[i] > right_a[i] for i in right_a)
    n = only_a + only_b
    tail = sum(comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2 ** n
    return {"n": len(right_a), "only_a": only_a, "only_b": only_b,
            "p": round(min(1.0, 2 * tail), 4)}
