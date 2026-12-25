"""CPU tests for the load test: a fake streaming server, no vLLM and no GPU."""
import asyncio
import json

import pytest

from slimserve.benchmark.load_test import RequestTiming, pack_tools, run_cell, summarize

pytest.importorskip("aiohttp")
from aiohttp import web

FIRST_TOKEN_S = 0.05
DECODE_S = 0.05


class WordTokenizer:
    """One token per word; tools add their description to the prompt."""
    def apply_chat_template(self, messages, tools=None, **_):
        words = [t["description"] for t in tools or []]
        return " ".join(["sys", *words, messages[0]["content"]])

    def __call__(self, text, **_):
        return {"input_ids": text.split()}


def _with_server(handler, coro_fn):
    async def main():
        app = web.Application()
        app.router.add_post("/v1/completions", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            return await coro_fn(f"http://127.0.0.1:{port}")
        finally:
            await runner.cleanup()
    return asyncio.run(main())


def test_run_cell_times_first_token_and_holds_concurrency():
    live = peak = 0
    seen = []

    async def handler(request):
        nonlocal live, peak
        body = await request.json()
        seen.append(body["prompt"][0])
        live += 1
        peak = max(peak, live)
        resp = web.StreamResponse()
        await resp.prepare(request)
        await asyncio.sleep(FIRST_TOKEN_S)
        await resp.write(b'data: {"choices": [{"text": "a"}]}\n\n')
        await asyncio.sleep(DECODE_S)
        usage = {"choices": [], "usage": {"completion_tokens": body["max_tokens"]}}
        await resp.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())
        live -= 1
        return resp

    prompts = [[i] for i in range(12)]
    timings, elapsed = _with_server(
        handler, lambda url: run_cell(url, "m", prompts, concurrency=4, max_tokens=7))

    assert sorted(seen) == list(range(12))        # every prompt sent exactly once
    assert peak == 4
    assert all(t.completion_tokens == 7 for t in timings)
    for t in timings:
        assert t.ttft_ms >= FIRST_TOKEN_S * 1000 * 0.9
        assert t.latency_ms - t.ttft_ms >= DECODE_S * 1000 * 0.9
    assert elapsed >= 3 * (FIRST_TOKEN_S + DECODE_S) * 0.9    # 12 requests / 4 = 3 rounds


def test_run_cell_raises_on_http_error():
    async def handler(_request):
        return web.Response(status=400, text="too long")

    with pytest.raises(RuntimeError, match="too long"):
        _with_server(handler, lambda url: run_cell(url, "m", [[1]], 1, 4))


def test_pack_tools_skips_overshoot_and_stays_under_target():
    pool = [{"description": "w " * n} for n in (40, 90, 59)]
    tools, used = pack_tools(WordTokenizer(), pool, 100)
    assert [len(t["description"].split()) for t in tools] == [40, 59]
    assert used == 99


def test_pack_tools_returns_closest_fit_when_nothing_closes_the_gap():
    pool = [{"description": "w " * n} for n in (80, 30, 40)]     # 80% full, all others too big
    tools, used = pack_tools(WordTokenizer(), pool, 100)
    assert len(tools) == 1
    assert used == 80


def test_pack_tools_raises_when_pool_is_too_small():
    with pytest.raises(ValueError):
        pack_tools(WordTokenizer(), [{"description": "w"}], 100)


def test_summarize_throughput():
    out = summarize([RequestTiming(10, 100, 32), RequestTiming(30, 200, 32)], elapsed_s=2.0)
    assert out["tokens_per_s"] == 32.0
    assert out["requests"] == 2
