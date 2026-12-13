"""Additional unit tests covering edge cases, HTTP proxy, multi-path ops, and subtree concurrency."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from depcache_mcp import (
    CacheEngine,
    CacheStrategy,
    MCPProxy,
    ResourceURIExtractor,
    ToolClass,
    ToolClassifier,
    URIExtractionResult,
)
from depcache_mcp.classifier import classify_sql_statement
from depcache_mcp.protocol import HTTPMCPProxy, StdioMCPProxy


def _ok(text: str, req_id: int = 1) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": text}]}}


def test_explain_query_plan_and_explain_delete_classification():
    assert classify_sql_statement("EXPLAIN QUERY PLAN SELECT * FROM users") == ToolClass.READ
    assert classify_sql_statement("EXPLAIN DELETE FROM users WHERE id = 1") == ToolClass.MUTATE


def test_uri_extraction_result_all_epoch_uris():
    res = URIExtractionResult(
        exact_uris={"fs:///a.py"},
        ancestor_uris={"fs:///"},
        subtree_uris={"subtree:fs:///"},
    )
    assert res.all_epoch_uris() == {"fs:///a.py", "fs:///", "subtree:fs:///"}


async def test_multi_path_rename_invalidates_both_src_and_dst(tmp_path: Path):
    engine = CacheEngine(strategy=CacheStrategy.DEPCACHE, uri_extractor=ResourceURIExtractor(tmp_path))
    state = {"a": "v1", "b": "old_b"}

    async def read_a():
        return _ok(state["a"])

    async def read_b():
        return _ok(state["b"])

    async def rename_a_to_b():
        state["b"] = "moved_from_a"
        state["a"] = "missing"
        return _ok("renamed")

    await engine.execute_call("fs", "read_file", {"path": "a.py"}, read_a)
    await engine.execute_call("fs", "read_file", {"path": "b.py"}, read_b)
    await engine.execute_call("fs", "rename_file", {"src": "a.py", "dst": "b.py"}, rename_a_to_b)

    ra = await engine.execute_call("fs", "read_file", {"path": "a.py"}, read_a)
    rb = await engine.execute_call("fs", "read_file", {"path": "b.py"}, read_b)
    assert ra["result"]["content"][0]["text"] == "missing"
    assert rb["result"]["content"][0]["text"] == "moved_from_a"
    assert engine.hits == 0


async def test_subtree_toctou_race_list_dir_vs_write_file(tmp_path: Path):
    """Agent A slow list_dir('src') overlapping Agent B write_file('src/new.py') aborts admission."""
    engine = CacheEngine(strategy=CacheStrategy.DEPCACHE, uri_extractor=ResourceURIExtractor(tmp_path))
    files = ["a.py"]
    started = asyncio.Event()
    wrote = asyncio.Event()

    async def slow_list():
        snap = list(files)
        started.set()
        await wrote.wait()
        return _ok(",".join(snap))

    async def fast_write():
        files.append("new.py")
        return _ok("ok")

    async def fresh_list():
        return _ok(",".join(files))

    t_list = asyncio.create_task(engine.execute_call("fs", "list_dir", {"path": "src"}, slow_list))
    await started.wait()
    await engine.execute_call("fs", "write_file", {"path": "src/new.py"}, fast_write)
    wrote.set()

    await t_list
    assert engine.stale_aborts == 1
    r_fresh = await engine.execute_call("fs", "list_dir", {"path": "src"}, fresh_list)
    assert r_fresh["result"]["content"][0]["text"] == "a.py,new.py"


async def test_rest_create_issue_invalidates_list_but_keeps_unrelated_item():
    engine = CacheEngine(strategy=CacheStrategy.DEPCACHE)
    calls = {"list": 0, "item99": 0}

    async def list_up():
        calls["list"] += 1
        return _ok(f"list_v{calls['list']}")

    async def item99_up():
        calls["item99"] += 1
        return _ok("issue_99")

    async def create_up():
        return _ok("created_100")

    await engine.execute_call("rest", "list_issues", {}, list_up)
    await engine.execute_call("rest", "get_issue", {"issue_id": 99}, item99_up)
    await engine.execute_call("rest", "create_issue", {"title": "new bug"}, create_up)

    r_list = await engine.execute_call("rest", "list_issues", {}, list_up)
    r_99 = await engine.execute_call("rest", "get_issue", {"issue_id": 99}, item99_up)
    assert r_list["result"]["content"][0]["text"] == "list_v2"
    assert r_99["result"]["content"][0]["text"] == "issue_99"
    assert calls["item99"] == 1
    assert engine.hits == 1


async def test_mutate_global_and_clear_evict_entire_cache():
    engine = CacheEngine(strategy=CacheStrategy.DEPCACHE)

    async def up():
        return _ok("ok")

    await engine.execute_call("fs", "read_file", {"path": "/a.py"}, up)
    await engine.execute_call("fs", "read_file", {"path": "/b.py"}, up)
    assert engine.stats()["cache_size"] == 2

    # Unknown tool -> MUTATE_GLOBAL -> clears all entries
    await engine.execute_call("fs", "mystery_op", {}, up)
    assert engine.stats()["cache_size"] == 0

    await engine.execute_call("fs", "read_file", {"path": "/c.py"}, up)
    engine.clear()
    assert engine.stats()["cache_size"] == 0


async def test_http_mcp_proxy_roundtrip_with_mock_transport():
    upstream_hits = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal upstream_hits
        upstream_hits += 1
        body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json=_ok(f"http_{upstream_hits}", req_id=body["id"]))

    engine = CacheEngine(strategy=CacheStrategy.DEPCACHE)
    http_proxy = HTTPMCPProxy(MCPProxy(engine, server_id="rest"), "http://mcp.local/rpc")
    await http_proxy._client.aclose()
    http_proxy._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    try:
        r1 = await http_proxy.request(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "get_issue", "arguments": {"issue_id": 7}}}
        )
        r2 = await http_proxy.request(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "get_issue", "arguments": {"issue_id": 7}}}
        )
        assert r1["result"]["content"][0]["text"] == "http_1"
        assert r2["result"]["content"][0]["text"] == "http_1"
        assert r2["id"] == 2
        assert upstream_hits == 1
    finally:
        await http_proxy.close()


async def test_stdio_proxy_raises_if_not_started():
    engine = CacheEngine(strategy=CacheStrategy.DEPCACHE)
    proxy = StdioMCPProxy(MCPProxy(engine), ["python3"])
    with pytest.raises(RuntimeError):
        await proxy.send_upstream({"jsonrpc": "2.0", "id": 1, "method": "ping"})
