"""Score a model on BFCL's single- and parallel-call questions, then compare models.

    # one model per run; skips a model that is already scored
    python -m scripts.run_bfcl --config configs/student_1p5b_base.yaml

    # accuracy tables, then each pair question by question (no GPU needed)
    python -m scripts.run_bfcl --compare student_1p5b_base student_1p5b_gold student_1p5b_mixed

Writes one row per question to results/bfcl_items/<config_name>.csv.
"""
from __future__ import annotations

import argparse
import csv
from itertools import combinations
from pathlib import Path

import yaml

from slimserve.evaluation.bfcl_compare import GROUPS, paired, summarize

OUT_DIR = Path("results/bfcl_items")


def _load(name: str) -> list[dict]:
    with open(OUT_DIR / f"{name}.csv", newline="") as f:
        return [{k: v if k in ("category", "id") else int(v) for k, v in row.items()}
                for row in csv.DictReader(f)]


def _score(config: str, model: str | None) -> None:
    with open(config) as f:
        cfg = yaml.safe_load(f)
    out = OUT_DIR / f"{cfg['config_name']}.csv"
    if out.exists():
        print(f"skip {cfg['config_name']}: already in {out}")
        return
    if model:
        cfg["model_path"] = model

    import slimserve.pipeline  # noqa: F401  side-effect: register engines
    from slimserve.core.config import engine_config_from_dict
    from slimserve.core.registry import build
    from slimserve.evaluation.bfcl_evaluator import BFCLEvaluator

    engine = build("engine", cfg["engine"], engine_config_from_dict(cfg))
    evaluator = BFCLEvaluator(categories=[c for group in GROUPS.values() for c in group])
    evaluator.evaluate(engine)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(evaluator.items[0]))
        writer.writeheader()
        writer.writerows(evaluator.items)
    print(f"wrote {len(evaluator.items)} questions to {out}")


def _compare(names: list[str]) -> None:
    runs = {name: _load(name) for name in names}
    for name, items in runs.items():
        print(f"\n{name}")
        for row in summarize(items):
            print(f"  {row['category']:<23} n={row['n']:<4} tool {row['tool_acc']:.3f}"
                  f"  arg {row['arg_acc']:.3f}  too few {row['too_few']:.3f}"
                  f"  too many {row['too_many']:.3f}")
    for a, b in combinations(names, 2):
        print(f"\n{a} (A) vs {b} (B)")
        for group in GROUPS:
            for metric in ("tool_ok", "arg_ok"):
                r = paired(runs[a], runs[b], group, metric)
                print(f"  {group:<8} {metric:<7} only A right {r['only_a']:<3}"
                      f" only B right {r['only_b']:<3} p={r['p']:.3f}  (n={r['n']})")


def main() -> None:
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", help="score this model")
    mode.add_argument("--compare", nargs="+", metavar="CONFIG_NAME", help="models to compare")
    p.add_argument("--model", help="override model_path (e.g. a local checkpoint dir)")
    args = p.parse_args()
    if args.compare:
        _compare(args.compare)
    else:
        _score(args.config, args.model)


if __name__ == "__main__":
    main()
