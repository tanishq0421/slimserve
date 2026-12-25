"""Is the teacher less certain on parallel tool calls than on single ones?

    python -m scripts.run_teacher_entropy --num 300

Loads the teacher in 4-bit exactly as the logit-KD build did, so this measures the
same soft labels the student was trained on. Writes results/teacher_entropy.csv;
per-token rows go to data/ (gitignored).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from slimserve.data.xlam import call_examples
from slimserve.evaluation.parse import xlam_tools_to_openai
from slimserve.evaluation.teacher_entropy import score_example, summarize


def _write_csv(path: str, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--teacher-model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--num", type=int, default=300, help="examples of each kind")
    p.add_argument("--out", default="results/teacher_entropy.csv")
    args = p.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(args.teacher_model)
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.teacher_model, quantization_config=quant,
        torch_dtype=torch.float16, device_map={"": 0}).eval()

    summary: list[dict] = []
    raw: list[dict] = []
    for kind, parallel in (("single", False), ("parallel", True)):
        scored: list[list[dict]] = []
        for i, (query, tools, answers) in enumerate(call_examples(args.num, parallel)):
            tokens = score_example(model, tokenizer, query,
                                   xlam_tools_to_openai(tools), answers)
            if tokens is None:
                continue
            scored.append(tokens)
            raw += [{"kind": kind, "example": i, "position": j, **t}
                    for j, t in enumerate(tokens)]
            if (i + 1) % 50 == 0:
                print(f"  {kind}: {i + 1}/{args.num}", flush=True)
        summary += [{"kind": kind, **row} for row in summarize(scored)]

    _write_csv("data/teacher_entropy_tokens.csv", raw)
    _write_csv(args.out, summary)
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
