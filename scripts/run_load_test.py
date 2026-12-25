"""Schema length x concurrency sweep, with the prefix cache on and off.

    python -m scripts.run_load_test --config configs/student_1p5b_gold.yaml
    python -m scripts.run_load_test --config configs/teacher_int4_awq.yaml

Starts ``vllm serve`` once per cache setting and appends one row per cell to
results/load_test.csv. Cells already in the CSV are skipped, so a killed session
can be re-run.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import yaml

from slimserve.benchmark.load_test import pack_tools, prompt_ids, run_cell, summarize
from slimserve.data.xlam import queries_and_tools

SCHEMA_TOKENS = [256, 512, 1024, 2048, 4096]
CONCURRENCY = [1, 4, 16, 32]
MAX_TOKENS = 32          # about one tool call
KEY = ("config_name", "prefix_cache", "schema_target", "concurrency")


def server_command(cfg: dict, prefix_cache: bool, port: int) -> list[str]:
    cmd = ["vllm", "serve", cfg["model_path"], "--port", str(port),
           "--dtype", "float16" if cfg["precision"] == "fp16" else "auto",
           "--max-num-seqs", str(cfg["max_num_seqs"]),
           "--gpu-memory-utilization", str(cfg["gpu_memory_utilization"]),
           "--max-model-len", str(cfg["max_model_len"]),
           "--tensor-parallel-size", str(cfg["tensor_parallel_size"]),
           "--enable-prefix-caching" if prefix_cache else "--no-enable-prefix-caching"]
    if cfg.get("quantization"):
        cmd += ["--quantization", cfg["quantization"]]
    return cmd


@contextmanager
def serve(cmd: list[str], url: str, log_path: Path, timeout_s: int = 1200):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.time() + timeout_s
            while True:
                if proc.poll() is not None or time.time() > deadline:
                    tail = "\n".join(log_path.read_text().splitlines()[-30:])
                    raise RuntimeError(f"server did not start, see {log_path}:\n{tail}")
                try:
                    urllib.request.urlopen(f"{url}/health", timeout=5)
                    break
                except (urllib.error.URLError, OSError):
                    time.sleep(2)
            yield
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def done_cells(path: Path) -> set[tuple[str, ...]]:
    if not path.exists():
        return set()
    with path.open(newline="") as f:
        return {tuple(row[k] for k in KEY) for row in csv.DictReader(f)}


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def cell_key(cfg: dict, prefix_cache: bool, target: int, concurrency: int) -> tuple[str, ...]:
    return (cfg["config_name"], "on" if prefix_cache else "off", str(target), str(concurrency))


def sweep(cfg: dict, prefix_cache: bool, tokenizer, queries: list[str],
          packed: dict[int, tuple[list[dict], int]], url: str, out: Path) -> None:
    model = cfg["model_path"]
    done = done_cells(out)
    fresh = iter(queries)                # each query is sent once per server
    for target, (tools, schema_tokens) in packed.items():
        warmup = [prompt_ids(tokenizer, next(fresh), tools)]
        asyncio.run(run_cell(url, model, warmup, 1, MAX_TOKENS))
        for concurrency in CONCURRENCY:
            count = max(64, 4 * concurrency)
            prompts = [prompt_ids(tokenizer, next(fresh), tools) for _ in range(count)]
            key = cell_key(cfg, prefix_cache, target, concurrency)
            if key in done:
                continue
            timings, elapsed = asyncio.run(
                run_cell(url, model, prompts, concurrency, MAX_TOKENS))
            row = {**dict(zip(KEY, key)),
                   "schema_tokens": schema_tokens,
                   "num_tools": len(tools),
                   "prompt_tokens_mean": round(sum(map(len, prompts)) / count, 1),
                   **summarize(timings, elapsed)}
            append_row(out, row)
            print(row, flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--model", help="override model_path (e.g. a local checkpoint dir)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--out", default="results/load_test.csv")
    args = p.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.model:
        cfg["model_path"] = args.model

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_path"])
    per_length = 1 + sum(max(64, 4 * c) for c in CONCURRENCY)
    queries, pool = queries_and_tools(per_length * len(SCHEMA_TOKENS))
    # Pack before starting a server, so a bad pool fails in seconds, not minutes.
    packed = {target: pack_tools(tokenizer, pool, target) for target in SCHEMA_TOKENS}
    print("schema tokens:", {t: size for t, (_, size) in packed.items()}, flush=True)

    url = f"http://127.0.0.1:{args.port}"
    for prefix_cache in (False, True):
        cells = {cell_key(cfg, prefix_cache, t, c) for t in SCHEMA_TOKENS for c in CONCURRENCY}
        if cells <= done_cells(Path(args.out)):
            continue
        log = Path("data/logs") / f"{cfg['config_name']}_cache_{prefix_cache}.log"
        with serve(server_command(cfg, prefix_cache, args.port), url, log):
            sweep(cfg, prefix_cache, tokenizer, queries, packed, url, Path(args.out))


if __name__ == "__main__":
    main()
