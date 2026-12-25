"""How unsure is the teacher, token by token, when it writes a tool call?

The write-up explains the distillation tie with "the teacher is near one-hot" but
never measured it. This scores the teacher on gold tool calls (teacher-forced) and
splits its uncertainty by what each token decides:

    name    which tool to call
    args    the arguments JSON
    stop    after a call closes: end the turn, or open another call
    syntax  everything else (tags, braces, the "name"/"arguments" keys)

Averaging over all tokens would hide the answer, since syntax is most of the output
and always certain.
"""
from __future__ import annotations

import json
from statistics import mean

ROLES = ("name", "args", "stop", "syntax")


def render_calls(answers: list[dict]) -> tuple[str, list[tuple[int, int, str]]]:
    """Qwen-style tool-call text, plus (start, end, role) character spans."""
    text = ""
    spans: list[tuple[int, int, str]] = []

    def add(piece: str, role: str | None = None) -> None:
        nonlocal text
        if role:
            spans.append((len(text), len(text) + len(piece), role))
        text += piece

    for i, call in enumerate(answers):
        if i:
            add("\n", "stop")            # chose another call over ending the turn
        add('<tool_call>\n{"name": "')
        add(call["name"], "name")
        add('", "arguments": ')
        add(json.dumps(call.get("arguments", {})), "args")
        add("}\n</tool_call>")
    return text, spans


def token_roles(offsets: list[tuple[int, int]],
                spans: list[tuple[int, int, str]]) -> list[str]:
    """Role of each token: the first span it overlaps, else syntax."""
    return [
        next((role for s, e, role in spans if start < e and end > s), "syntax")
        for start, end in offsets
    ]


def token_uncertainty(logits, top_k: int = 50, temperature: float = 2.0) -> dict:
    """Per-row uncertainty of ``logits`` [n, V].

    ``entropy`` (nats) and ``top1`` describe the teacher's real distribution.
    ``entropy_kd`` is what logit KD trained on: top-k only, softened by temperature.
    """
    import torch

    logits = logits.float()
    logp = torch.log_softmax(logits, dim=-1)
    logp_kd = torch.log_softmax(logits.topk(top_k, dim=-1).values / temperature, dim=-1)
    return {
        "entropy": -(logp.exp() * logp).sum(-1),
        "entropy_kd": -(logp_kd.exp() * logp_kd).sum(-1),
        "top1": logp.max(-1).values.exp(),
    }


def score_example(model, tokenizer, query: str, tools: list[dict], answers: list[dict],
                  max_len: int = 4096) -> list[dict] | None:
    """One row per completion token, or None if the example is longer than ``max_len``."""
    import torch

    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": query}], tools=tools or None,
        add_generation_prompt=True, tokenize=False)
    text, spans = render_calls(answers)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    completion = enc["input_ids"] + [tokenizer.eos_token_id]
    roles = token_roles(enc["offset_mapping"], spans) + ["stop"]
    if len(prompt_ids) + len(completion) > max_len:
        return None

    ids = torch.tensor([prompt_ids + completion], device=model.device)
    with torch.no_grad():
        # Position i predicts token i+1, so drop the last row.
        logits = model(ids, logits_to_keep=len(completion) + 1).logits[0, :-1]
    scores = {k: v.tolist() for k, v in token_uncertainty(logits).items()}
    return [{"role": role, **{k: v[i] for k, v in scores.items()}}
            for i, role in enumerate(roles)]


def load_checkpoint(path: str, teacher: str) -> dict[tuple[str, int], list[dict]]:
    """Scored examples already on disk for ``teacher``, keyed by (kind, example).

    One JSON record per line. A killed run can leave half a line at the end; it is cut
    off here so the next append starts clean.
    """
    try:
        with open(path, "rb+") as f:
            data = f.read()
            end = data.rfind(b"\n") + 1
            f.truncate(end)
    except FileNotFoundError:
        return {}
    records = [json.loads(line) for line in data[:end].splitlines()]
    return {(r["kind"], r["example"]): r["tokens"] for r in records
            if r["teacher"] == teacher}


def summarize(examples: list[list[dict]], seed: int = 0) -> list[dict]:
    """Mean uncertainty per role, with a 95% bootstrap interval on entropy.

    Tokens within one example are correlated, so each example is averaged first and
    the bootstrap resamples examples, not tokens.
    """
    import random

    rng = random.Random(seed)
    out: list[dict] = []
    for role in ROLES:
        per_example = [
            {k: mean(t[k] for t in tokens) for k in ("entropy", "entropy_kd", "top1")}
            for tokens in ([t for t in ex if t["role"] == role] for ex in examples)
            if tokens
        ]
        if not per_example:
            continue
        ent = [e["entropy"] for e in per_example]
        boots = sorted(mean(rng.choices(ent, k=len(ent))) for _ in range(1000))
        all_tokens = [t for ex in examples for t in ex if t["role"] == role]
        out.append({
            "role": role,
            "examples": len(per_example),
            "tokens": len(all_tokens),
            "entropy": round(mean(ent), 4),
            "entropy_lo": round(boots[25], 4),
            "entropy_hi": round(boots[974], 4),
            "entropy_kd": round(mean(e["entropy_kd"] for e in per_example), 4),
            "top1": round(mean(e["top1"] for e in per_example), 4),
            "unsure_frac": round(mean(t["top1"] < 0.9 for t in all_tokens), 4),
        })
    return out
