"""Score a model on BFCL's multi-turn conversations, then compare models.

    # one model per run; skips whatever is already scored
    python -m scripts.run_multi_turn --config configs/student_1p5b_base.yaml

    # compare (no GPU needed)
    python -m scripts.run_multi_turn --compare student_1p5b_base student_1p5b_gold

Writes one row per episode to results/bfcl_multi_turn/<config_name>_<mode>.csv, and the full
chats to data/multi_turn/ (gitignored) for reading what went wrong.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import yaml

from slimserve.evaluation.bfcl_compare import clustered_diff
from slimserve.evaluation.multi_turn import MODES, episodes, play

OUT_DIR = Path("results/bfcl_multi_turn")
CHAT_DIR = Path("data/multi_turn")
MAX_CONTEXT = 32768                        # two apps' tool docs alone can pass 8k tokens


def _load(name: str, mode: str) -> list[dict]:
    with open(OUT_DIR / f"{name}_{mode}.csv", newline="") as f:
        return [{k: v if k in ("id", "outcome") else int(v) for k, v in row.items()}
                for row in csv.DictReader(f)]


def _score(config: str, model: str | None) -> None:
    with open(config) as f:
        cfg = yaml.safe_load(f)
    name = cfg["config_name"]
    todo = [m for m in MODES if not (OUT_DIR / f"{name}_{m}.csv").exists()]
    if not todo:
        print(f"skip {name}: already in {OUT_DIR}")
        return
    if model:
        cfg["model_path"] = model
    cfg["max_model_len"] = MAX_CONTEXT

    import slimserve.pipeline  # noqa: F401  side-effect: register engines
    from slimserve.core.config import engine_config_from_dict
    from slimserve.core.registry import build

    engine = build("engine", cfg["engine"], engine_config_from_dict(cfg))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHAT_DIR.mkdir(parents=True, exist_ok=True)
    for mode in todo:
        print(f"{name}: {mode}", flush=True)
        eps = episodes(mode, max_context=MAX_CONTEXT)
        play(engine, eps)
        with open(CHAT_DIR / f"{name}_{mode}.jsonl", "w") as f:
            f.writelines(json.dumps({**e.row(), "messages": e.messages}) + "\n" for e in eps)
        rows = [e.row() for e in eps]
        with open(OUT_DIR / f"{name}_{mode}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"  {sum(r['ok'] for r in rows)}/{len(rows)} right", flush=True)


def _rate(rows: list[dict]) -> str:
    return f"{sum(r['ok'] for r in rows) / len(rows):.3f} (n={len(rows)})" if rows else "-"


def _compare(names: list[str]) -> None:
    for mode in MODES:
        runs = {name: _load(name, mode) for name in names}
        print(f"\n== {mode}")
        for name, rows in runs.items():
            print(f"{name}: {_rate(rows)}")
            if mode == "turn":
                print(f"  turns needing one call  {_rate([r for r in rows if r['gold_calls'] == 1])}")
                print(f"  turns needing several   {_rate([r for r in rows if r['gold_calls'] > 1])}")
            print(f"  outcomes {dict(Counter(r['outcome'] for r in rows).most_common())}")
        for a, b in combinations(names, 2):
            d = clustered_diff(runs[a], runs[b])
            print(f"{b} minus {a}: {d['diff']:+.3f}  (95% interval {d['low']:+.3f} to {d['high']:+.3f})")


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
