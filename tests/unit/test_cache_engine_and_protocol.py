"""Unit tests for CacheEngine (all 4 strategies, concurrency TOCTOU, LRU, errors) and MCPProxy."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from depcache_mcp import (
    CacheEngine,
    CacheStrategy,
    MCPProxy,
    ResourceURIExtractor,
)
from depcache_mcp.cache_engine import canonical_cache_key, is_error_response
from depcache_mcp.protocol import StdioMCPProxy


def _ok(text: str, req_id: int = 1) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": text}]}}


def test_canonical_key_is_json_key_order_invariant():
    k1 = canonical_cache_key("s1", "read_file", {"a": 1, "b": 2})
    k2 = canonical_cache_key("s1", "read_file", {"b": 2, "a": 1})
    assert k1 == k2


def test_is_error_response_detection():
    assert is_error_response({"jsonrpc": "2.0", "id": 1, "error": {"code": -32000, "message": "boom"}})
    assert is_error_response({"jsonrpc": "2.0", "id": 1, "result": {"isError": True, "content": []}})
    assert not is_error_response(_ok("fine"))


async def test_no_cache_strategy_always_hits_upstream():
    engine = CacheEngine(strategy=CacheStrategy.NO_CACHE)
    calls = 0

    async def upstream():
        nonlocal calls
        calls += 1
        return _ok(f"v{calls}")

    r1 = await engine.execute_call("fs", "read_file", {"path": "/a.py"}, upstream)
    r2 = await engine.execute_call("fs", "read_file", {"path": "/a.py"}, upstream)
    assert calls == 2
    assert r1["result"]["content"][0]["text"] == "v1"
    assert r2["result"]["content"][0]["text"] == "v2"
    assert engine.bypasses == 2


async def test_naive_ttl_serves_stale_after_write_and_expires():
    engine = CacheEngine(strategy=CacheStrategy.NAIVE_TTL, ttl_seconds=0.05)
    state = {"val": "v1"}

    async def read_up():
        return _ok(state["val"])

    async def write_up():
        state["val"] = "v2"
        return _ok("written")

    await engine.execute_call("fs", "read_file", {"path": "/a.py"}, read_up)
    await engine.execute_call("fs", "write_file", {"path": "/a.py"}, write_up)

    # Immediately after write: Naive-TTL serves stale v1!
    stale_resp = await engine.execute_call("fs", "read_file", {"path": "/a.py"}, read_up)
    assert stale_resp["result"]["content"][0]["text"] == "v1"

    # After TTL expires: fetches fresh v2
    await asyncio.sleep(0.06)
    fresh_resp = await engine.execute_call("fs", "read_file", {"path": "/a.py"}, read_up)
    assert fresh_resp["result"]["content"][0]["text"] == "v2"


async def test_flush_all_evicts_unrelated_keys_while_depcache_keeps_them(tmp_path: Path):
    for strat, expected_b_hits in [(CacheStrategy.FLUSH_ALL, 0), (CacheStrategy.DEPCACHE, 1)]:
        engine = CacheEngine(strategy=strat, uri_extractor=ResourceURIExtractor(tmp_path))
        state = {"a": "a1", "b": "b1"}
        calls = {"a": 0, "b": 0}

        async def read_a():
            calls["a"] += 1
            return _ok(state["a"])

        async def read_b():
            calls["b"] += 1
            return _ok(state["b"])

        async def write_a():
            state["a"] = "a2"
            return _ok("ok")

        await engine.execute_call("fs", "read_file", {"path": "a.py"}, read_a)
        await engine.execute_call("fs", "read_file", {"path": "b.py"}, read_b)
        await engine.execute_call("fs", "write_file", {"path": "a.py"}, write_a)

        # Read a.py (must be fresh a2 in both strategies)
        ra = await engine.execute_call("fs", "read_file", {"path": "a.py"}, read_a)
        assert ra["result"]["content"][0]["text"] == "a2"

        # Read b.py (DepCache hits cache; Flush-All misses!)
        rb = await engine.execute_call("fs", "read_file", {"path": "b.py"}, read_b)
        assert rb["result"]["content"][0]["text"] == "b1"
        assert engine.hits == expected_b_hits


async def test_path_aliasing_hits_same_cache_entry(tmp_path: Path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "x.py").write_text("x=1\n")
    engine = CacheEngine(strategy=CacheStrategy.DEPCACHE, uri_extractor=ResourceURIExtractor(tmp_path))
    calls = 0

    async def upstream():
        nonlocal calls
        calls += 1
        return _ok("content")

    await engine.execute_call("fs", "read_file", {"path": "src/x.py"}, upstream)
    await engine.execute_call("fs", "read_file", {"path": "./src/../src/x.py"}, upstream)
    assert calls == 1
    assert engine.hits == 1


async def test_errors_and_volatile_tools_are_never_cached():
    engine = CacheEngine(strategy=CacheStrategy.DEPCACHE)
    err_calls = 0
    vol_calls = 0

    async def err_up():
        nonlocal err_calls
        err_calls += 1
        return {"jsonrpc": "2.0", "id": 1, "result": {"isError": True, "content": [{"type": "text", "text": "fail"}]}}

    async def time_up():
        nonlocal vol_calls
        vol_calls += 1
        return _ok(f"t={vol_calls}")

    await engine.execute_call("fs", "read_file", {"path": "/bad.py"}, err_up)
    await engine.execute_call("fs", "read_file", {"path": "/bad.py"}, err_up)
    assert err_calls == 2
    assert engine.error_skips == 2
    assert engine.stats()["cache_size"] == 0

    await engine.execute_call("sys", "get_current_time", {}, time_up)
    await engine.execute_call("sys", "get_current_time", {}, time_up)
    assert vol_calls == 2
    assert engine.bypasses == 2


async def test_lru_eviction_enforces_max_entries_and_cleans_graph():
    engine = CacheEngine(strategy=CacheStrategy.DEPCACHE, max_entries=2)

    async def up():
        return _ok("data")

    await engine.execute_call("fs", "read_file", {"path": "/1.py"}, up)
    await engine.execute_call("fs", "read_file", {"path": "/2.py"}, up)
    # Touch /1.py so /2.py becomes LRU
    await engine.execute_call("fs", "read_file", {"path": "/1.py"}, up)
    # Insert /3.py -> evicts /2.py
    await engine.execute_call("fs", "read_file", {"path": "/3.py"}, up)

    assert engine.stats()["cache_size"] == 2
    assert engine.dep_graph.stats()["tracked_keys"] == 2
    assert engine.total_evictions == 1


async def test_concurrent_2_agent_toctou_race_prevented_by_epoch_guard(tmp_path: Path):
    """Agent A starts a slow READ; Agent B completes a MUTATE before A returns.

    Epoch guard MUST abort A's cache admission (STALE_ABORT) so subsequent reads
    never receive A's stale payload.
    """
    engine = CacheEngine(strategy=CacheStrategy.DEPCACHE, uri_extractor=ResourceURIExtractor(tmp_path))
    state = {"val": "old_v1"}
    read_started = asyncio.Event()
    write_done = asyncio.Event()

    async def slow_read_agent_a():
        snapshot = state["val"]
        read_started.set()
        await write_done.wait()
        return _ok(snapshot)

    async def fast_write_agent_b():
        state["val"] = "new_v2"
        return _ok("ok")

    async def fresh_read_agent_c():
        return _ok(state["val"])

    task_a = asyncio.create_task(engine.execute_call("fs", "read_file", {"path": "shared.py"}, slow_read_agent_a))
    await read_started.wait()

    await engine.execute_call("fs", "write_file", {"path": "shared.py"}, fast_write_agent_b)
    write_done.set()

    resp_a = await task_a
    assert resp_a["result"]["content"][0]["text"] == "old_v1"
    assert engine.stale_aborts == 1
    assert engine.stats()["cache_size"] == 0

    # Agent C reads after the race: MUST get fresh new_v2, not poisoned old_v1!
    resp_c = await engine.execute_call("fs", "read_file", {"path": "shared.py"}, fresh_read_agent_c)
    assert resp_c["result"]["content"][0]["text"] == "new_v2"


async def test_telemetry_jsonl_written_and_valid(tmp_path: Path):
    log_file = tmp_path / "telemetry.jsonl"
    engine = CacheEngine(strategy=CacheStrategy.DEPCACHE, telemetry_path=log_file)

    async def up():
        return _ok("v1")

    await engine.execute_call("fs", "read_file", {"path": "/a.py"}, up, task_id="t1", turn=1)
    await engine.execute_call("fs", "read_file", {"path": "/a.py"}, up, task_id="t1", turn=2)

    lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0]["cache_status"] == "MISS"
    assert lines[1]["cache_status"] == "HIT"
    assert lines[1]["task_id"] == "t1"
    assert lines[1]["turn"] == 2


async def test_mcp_proxy_tools_list_registration_and_id_rebinding():
    engine = CacheEngine(strategy=CacheStrategy.DEPCACHE)
    proxy = MCPProxy(engine, server_id="demo")
    upstream_calls = 0

    async def mock_upstream(msg: dict[str, Any]) -> dict[str, Any]:
        nonlocal upstream_calls
        upstream_calls += 1
        if msg["method"] == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": msg["id"],
                "result": {"tools": [{"name": "custom_fetch", "annotations": {"readOnlyHint": True}}]},
            }
        if msg["method"] == "initialize":
            return {"jsonrpc": "2.0", "id": msg["id"], "result": {"protocolVersion": "2025-03-26"}}
        return _ok("payload", req_id=msg["id"])

    init_resp = await proxy.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize"}, mock_upstream)
    assert init_resp["result"]["protocolVersion"] == "2025-03-26"

    await proxy.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, mock_upstream)
    r1 = await proxy.handle_message(
        {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "custom_fetch", "arguments": {"path": "/x"}}},
        mock_upstream,
    )
    r2 = await proxy.handle_message(
        {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "custom_fetch", "arguments": {"path": "/x"}}},
        mock_upstream,
    )
    assert r1["id"] == 10
    assert r2["id"] == 11
    assert upstream_calls == 3  # initialize + tools/list + 1st call (2nd call was cached)
    assert engine.hits == 1


async def test_stdio_mcp_proxy_roundtrip(tmp_path: Path):
    """Verify StdioMCPProxy over real async subprocess pipes."""
    server_script = tmp_path / "echo_mcp.py"
    server_script.write_text(
        "import json, sys\n"
        "count = 0\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    count += 1\n"
        "    resp = {'jsonrpc': '2.0', 'id': msg.get('id'), 'result': {'content': [{'type': 'text', 'text': f'call_{count}'}]}}\n"
        "    sys.stdout.write(json.dumps(resp) + '\\n')\n"
        "    sys.stdout.flush()\n",
        encoding="utf-8",
    )

    engine = CacheEngine(strategy=CacheStrategy.DEPCACHE, uri_extractor=ResourceURIExtractor(tmp_path))
    stdio_proxy = StdioMCPProxy(MCPProxy(engine, server_id="fs"), [sys.executable, str(server_script)])
    await stdio_proxy.start()
    try:
        r1 = await stdio_proxy.request(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "read_file", "arguments": {"path": "a.py"}}}
        )
        r2 = await stdio_proxy.request(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "read_file", "arguments": {"path": "a.py"}}}
        )
        assert r1["result"]["content"][0]["text"] == "call_1"
        assert r2["result"]["content"][0]["text"] == "call_1"
        assert r2["id"] == 2
        assert engine.hits == 1
    finally:
        await stdio_proxy.stop()
