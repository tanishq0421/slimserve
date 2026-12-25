"""Closed-loop load test against a streaming server: TTFT vs tool-schema length.

BenchmarkRunner measures TTFT offline, one short prompt at a time, on a workload
that repeats 8 scenarios. vLLM's prefix cache is on by default, so those prompts
are already cached by the time TTFT is measured. This module measures the case it
can't see: long tool lists, many requests in flight, and a cache we control.

Every request in a cell shares one tool list (like an agent does) but asks a
different question, so a cache hit can only cover the tool schemas.
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass

from slimserve.benchmark.runner import _percentile


@dataclass(frozen=True)
class RequestTiming:
    ttft_ms: float
    latency_ms: float
    completion_tokens: int


def prompt_ids(tokenizer, query: str, tools: list[dict]) -> list[int]:
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": query}],
        tools=tools or None,
        add_generation_prompt=True,
        tokenize=False,
    )
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def pack_tools(tokenizer, pool: list[dict], target_tokens: int) -> tuple[list[dict], int]:
    """Take tools from ``pool`` until their schemas fill about ``target_tokens``.

    Returns the tools and the tokens they really add to the prompt, never more than
    the target. Tools that would overshoot are skipped; if none is small enough to
    close the last gap, the closest fit is returned.
    """
    base = len(prompt_ids(tokenizer, "", []))
    tools: list[dict] = []
    used = 0
    skipped = False
    for tool in pool:
        size = len(prompt_ids(tokenizer, "", tools + [tool])) - base
        if size <= target_tokens:
            tools.append(tool)
            used = size
        else:
            skipped = True
        if used >= 0.9 * target_tokens:
            break
    if not tools or (used < 0.9 * target_tokens and not skipped):
        raise ValueError(f"tool pool too small for {target_tokens} tokens (got {used})")
    return tools, used


async def _send(session, url: str, model: str, ids: list[int],
                max_tokens: int) -> RequestTiming:
    # ignore_eos fixes the output length, so cells differ only in prefill and load.
    body = {"model": model, "prompt": ids, "max_tokens": max_tokens,
            "temperature": 0.0, "ignore_eos": True, "stream": True,
            "stream_options": {"include_usage": True}}
    first = None
    tokens = 0
    t0 = time.perf_counter()
    async with session.post(f"{url}/v1/completions", json=body) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {await resp.text()}")
        async for raw in resp.content:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[len("data: "):])
            if "error" in event:
                raise RuntimeError(f"stream error: {event['error']}")
            if event.get("choices") and first is None:
                first = time.perf_counter()
            if event.get("usage"):
                tokens = event["usage"]["completion_tokens"]
    end = time.perf_counter()
    if first is None:
        raise RuntimeError("stream ended without a token")
    return RequestTiming((first - t0) * 1000.0, (end - t0) * 1000.0, tokens)


async def run_cell(url: str, model: str, prompts: list[list[int]], concurrency: int,
                   max_tokens: int) -> tuple[list[RequestTiming], float]:
    """Send ``prompts`` keeping ``concurrency`` in flight; return timings and wall time."""
    import aiohttp

    pending = iter(prompts)
    timings: list[RequestTiming] = []

    async def worker(session) -> None:
        for ids in pending:                       # shared iterator = closed loop
            timings.append(await _send(session, url, model, ids, max_tokens))

    timeout = aiohttp.ClientTimeout(total=None, sock_read=600)
    connector = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        t0 = time.perf_counter()
        await asyncio.gather(*(worker(session) for _ in range(concurrency)))
        return timings, time.perf_counter() - t0


def summarize(timings: list[RequestTiming], elapsed_s: float) -> dict[str, float]:
    ttft = [t.ttft_ms for t in timings]
    latency = [t.latency_ms for t in timings]
    # p95, not p99: a cell has 64-128 requests, so p99 would just be the slowest one.
    return {
        "requests": len(timings),
        "ttft_p50_ms": round(_percentile(ttft, 50), 1),
        "ttft_p95_ms": round(_percentile(ttft, 95), 1),
        "latency_p50_ms": round(_percentile(latency, 50), 1),
        "latency_p95_ms": round(_percentile(latency, 95), 1),
        "tokens_per_s": round(sum(t.completion_tokens for t in timings) / elapsed_s, 1),
    }
