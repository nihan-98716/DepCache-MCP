"""Regression tests covering all audit findings (SQL/REST, schema invalidation, epoch races, stdio, SSE)."""

from __future__ import annotations

from depcache_mcp.classifier import ToolClass, ToolClassifier

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from bench.servers import RESTIssueTrackerMCPServer, SQLiteMCPServer
from depcache_mcp.admission import AdmissionConfig
from depcache_mcp.cache_engine import CacheEngine, CacheStrategy
from depcache_mcp.protocol import HTTPMCPProxy, MCP_PROTOCOL_VERSION, MCPProxy, StdioMCPProxy
from depcache_mcp.uri_extractor import ResourceURIExtractor


@pytest.mark.asyncio
async def test_rest_search_issues_cached_and_invalidated_selectively(tmp_path: Path):
    """search_issues(query=...) must be classified as READ, cached, and invalidated only by issue writes."""
    srv = RESTIssueTrackerMCPServer(tmp_path / "rest.sqlite", min_latency_ms=0.0, max_latency_ms=0.0)
    srv.reset()
    engine = CacheEngine(strategy=CacheStrategy.DEPCACHE)
    proxy = MCPProxy(engine, server_id="rest")

    await proxy.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, srv.handle_request)

    # 1. Warm get_issue(1) and search_issues(query="Component 1")
    await proxy.handle_message(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "get_issue", "arguments": {"issue_id": 1}}},
        srv.handle_request,
    )
    r1 = await proxy.handle_message(
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "search_issues", "arguments": {"query": "Component 1"}}},
        srv.handle_request,
    )
    assert engine.last_event is not None
    assert engine.last_event.tool_class == "READ"
    assert engine.last_event.cache_status == "MISS"

    # 2. Repeat search_issues -> HIT, and get_issue(1) must STILL be cached (not globally evicted!)
    r2 = await proxy.handle_message(
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "search_issues", "arguments": {"query": "Component 1"}}},
        srv.handle_request,
    )
    assert engine.last_event.cache_status == "HIT"
    assert r2["result"] == r1["result"]

    await proxy.handle_message(
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "get_issue", "arguments": {"issue_id": 1}}},
        srv.handle_request,
    )
    assert engine.last_event.cache_status == "HIT"

    # 3. create_issue invalidates search_issues (collection subtree) while keeping get_issue(1) intact
    await proxy.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "create_issue", "arguments": {"title": "Component 1 new regression", "body": "details"}},
        },
        srv.handle_request,
    )
    assert engine.last_event.cache_status == "MUTATE"

    r3 = await proxy.handle_message(
        {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "search_issues", "arguments": {"query": "Component 1"}}},
        srv.handle_request,
    )
    assert engine.last_event.cache_status == "MISS"
    assert "Component 1 new regression" in r3["result"]["content"][0]["text"]


@pytest.mark.asyncio
async def test_list_tables_invalidated_by_create_table_while_unrelated_table_stays_hot(tmp_path: Path):
    """Caching list_tables() followed by CREATE TABLE must return fresh tables on the next list_tables()."""
    srv = SQLiteMCPServer(tmp_path / "db.sqlite")
    srv.reset()
    engine = CacheEngine(strategy=CacheStrategy.DEPCACHE)
    proxy = MCPProxy(engine, server_id="sqlite")

    await proxy.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, srv.handle_request)

    # Warm list_tables() and SELECT * FROM users
    lt1 = await proxy.handle_message(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "list_tables", "arguments": {}}},
        srv.handle_request,
    )
    assert "ephemeral_metrics" not in lt1["result"]["content"][0]["text"]

    await proxy.handle_message(
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "run_sql", "arguments": {"sql": "SELECT * FROM users WHERE id = 1"}}},
        srv.handle_request,
    )

    # Confirm list_tables() hits before DDL
    await proxy.handle_message(
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "list_tables", "arguments": {}}},
        srv.handle_request,
    )
    assert engine.last_event is not None and engine.last_event.cache_status == "HIT"

    # DDL: CREATE TABLE invalidates sql://sqlite/__schema__ -> evicts list_tables()
    await proxy.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "run_sql", "arguments": {"sql": "CREATE TABLE ephemeral_metrics (id INTEGER PRIMARY KEY, val REAL)"}},
        },
        srv.handle_request,
    )

    lt2 = await proxy.handle_message(
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "list_tables", "arguments": {}}},
        srv.handle_request,
    )
    assert engine.last_event.cache_status == "MISS"
    assert "ephemeral_metrics" in lt2["result"]["content"][0]["text"]

    # Unrelated table read (users) must still be cached!
    await proxy.handle_message(
        {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "run_sql", "arguments": {"sql": "SELECT * FROM users WHERE id = 1"}}},
        srv.handle_request,
    )
    assert engine.last_event.cache_status == "HIT"


@pytest.mark.asyncio
async def test_unknown_resource_global_read_invalidated_and_concurrent_epoch_aborted():
    """An unscoped read (no extractable URI) must be invalidated by targeted writes and abort on overlap."""
    engine = CacheEngine(strategy=CacheStrategy.DEPCACHE)
    version = {"v": 1}

    async def read_global() -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": f"v={version['v']}"}]}}

    async def write_targeted() -> dict[str, Any]:
        version["v"] += 1
        return {"jsonrpc": "2.0", "id": 2, "result": {"content": [{"type": "text", "text": "ok"}]}}

    # 1. Sequential invalidation
    r1 = await engine.execute_call("srv", "get_summary", {}, read_global)
    assert r1["result"]["content"][0]["text"] == "v=1"
    await engine.execute_call("srv", "get_summary", {}, read_global)
    assert engine.last_event is not None and engine.last_event.cache_status == "HIT"

    await engine.execute_call("srv", "write_file", {"path": "a.py"}, write_targeted)
    r2 = await engine.execute_call("srv", "get_summary", {}, read_global)
    assert engine.last_event.cache_status == "MISS"
    assert r2["result"]["content"][0]["text"] == "v=2"

    # 2. Concurrent overlap: targeted mutation starts/finishes while unscoped read is in flight
    engine.clear()
    read_started = asyncio.Event()
    write_done = asyncio.Event()

    async def slow_global_read() -> dict[str, Any]:
        read_started.set()
        await write_done.wait()
        return {"jsonrpc": "2.0", "id": 3, "result": {"content": [{"type": "text", "text": "stale_v2"}]}}

    async def fast_write() -> dict[str, Any]:
        await read_started.wait()
        version["v"] = 3
        res = {"jsonrpc": "2.0", "id": 4, "result": {"content": [{"type": "text", "text": "ok"}]}}
        write_done.set()
        return res

    await asyncio.gather(
        engine.execute_call("srv", "get_summary", {}, slow_global_read),
        engine.execute_call("srv", "write_file", {"path": "b.py"}, fast_write),
    )
    assert engine.stale_aborts == 1
    assert engine.stats()["cache_size"] == 0


@pytest.mark.asyncio
async def test_adaptive_empty_store_mutation_concurrent_with_unseen_read_aborts_stale_fill():
    """Regression for Audit 2D: adaptive mode must lock & bump epochs before+after even when cache is empty."""
    cfg = AdmissionConfig(latency_warmup_calls=2, overhead_multiplier=5.0, latency_threshold_ms=0.5)
    engine = CacheEngine(strategy=CacheStrategy.DEPCACHE_ADAPTIVE, admission_config=cfg)

    # Warm up fast_read so all previously seen tools on server "s" are fast-bypassed and store is empty.
    async def fast_upstream() -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": "fast"}]}}

    for _ in range(4):
        await engine.execute_call("s", "read_file", {"path": "fast.txt"}, fast_upstream)
    assert engine.stats()["cache_size"] == 0
    assert engine.admission.all_server_tools_fast_bypassed("s")

    # Now launch an UNSEEN read tool concurrently with a mutation while store is empty.
    read_in_flight = asyncio.Event()
    allow_read_finish = asyncio.Event()

    async def unseen_slow_read() -> dict[str, Any]:
        read_in_flight.set()
        await allow_read_finish.wait()
        return {"jsonrpc": "2.0", "id": 2, "result": {"content": [{"type": "text", "text": "stale_pre_write"}]}}

    async def overlapping_mutate() -> dict[str, Any]:
        await read_in_flight.wait()
        await asyncio.sleep(0.005)
        return {"jsonrpc": "2.0", "id": 3, "result": {"content": [{"type": "text", "text": "mutated"}]}}

    read_task = asyncio.create_task(
        engine.execute_call("s", "list_dir", {"path": "."}, unseen_slow_read)
    )
    await read_in_flight.wait()
    await engine.execute_call("s", "write_file", {"path": "new.txt"}, overlapping_mutate)
    allow_read_finish.set()
    await read_task

    assert engine.stale_aborts == 1
    assert engine.stats()["cache_size"] == 0


def test_delete_file_is_not_directory_op_while_rmdir_and_dir_rename_are(tmp_path: Path):
    """Single-file delete_file must not set is_directory_op=True; rmdir/rename/directory paths must."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")
    ext = ResourceURIExtractor(base_dir=tmp_path)

    del_file = ext.extract("delete_file", {"path": "src/a.py"})
    assert del_file.is_directory_op is False

    rm_dir = ext.extract("rmdir", {"path": "src"})
    assert rm_dir.is_directory_op is True

    rename_dir = ext.extract("rename", {"src": "src", "dst": "lib"})
    assert rename_dir.is_directory_op is True

    del_actual_dir = ext.extract("delete_file", {"path": "src"})
    assert del_actual_dir.is_directory_op is True


@pytest.mark.asyncio
async def test_principal_id_isolates_cache_entries_across_tenants():
    """Different authenticated principals must not share cached responses for identical tool calls."""
    engine = CacheEngine(strategy=CacheStrategy.DEPCACHE)
    calls = 0

    async def read_for(user: str) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {"jsonrpc": "2.0", "id": calls, "result": {"content": [{"type": "text", "text": f"secret-{user}"}]}}

    r_alice = await engine.execute_call("api", "get_issue", {"issue_id": 1}, lambda: read_for("alice"), principal_id="alice")
    r_bob = await engine.execute_call("api", "get_issue", {"issue_id": 1}, lambda: read_for("bob"), principal_id="bob")
    r_alice_2 = await engine.execute_call("api", "get_issue", {"issue_id": 1}, lambda: read_for("alice"), principal_id="alice")

    assert r_alice["result"]["content"][0]["text"] == "secret-alice"
    assert r_bob["result"]["content"][0]["text"] == "secret-bob"
    assert r_alice_2["result"]["content"][0]["text"] == "secret-alice"
    assert calls == 2
    assert engine.hits == 1


@pytest.mark.asyncio
async def test_stdio_proxy_concurrent_requests_dispatched_by_id(tmp_path: Path):
    """StdioMCPProxy must dispatch out-of-order concurrent stdout responses by JSON-RPC id."""
    server_script = tmp_path / "ooo_mcp_server.py"
    server_script.write_text(
        """
import json, sys, threading, time

lock = threading.Lock()

def handle(msg):
    req_id = msg.get("id")
    params = msg.get("params") or {}
    args = params.get("arguments") or {}
    delay = float(args.get("delay", 0.0))
    label = args.get("label", "none")
    if delay > 0:
        time.sleep(delay)
    resp = {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": label}]}}
    with lock:
        sys.stdout.write(json.dumps(resp) + "\\n")
        sys.stdout.flush()

threads = []
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    t = threading.Thread(target=handle, args=(msg,))
    t.start()
    threads.append(t)
for t in threads:
    t.join()
""".strip()
        + "\n",
        encoding="utf-8",
    )

    engine = CacheEngine(strategy=CacheStrategy.NO_CACHE)
    mcp_proxy = MCPProxy(engine, server_id="ooo")
    stdio = StdioMCPProxy(mcp_proxy, [sys.executable, str(server_script)])
    await stdio.start()
    try:
        # Request 1 is slow (120 ms), Request 2 is fast (0 ms); server replies to 2 before 1.
        r1, r2 = await asyncio.gather(
            stdio.request(
                {"jsonrpc": "2.0", "id": 101, "method": "tools/call", "params": {"name": "read_file", "arguments": {"path": "a.py", "delay": 0.12, "label": "slow_one"}}}
            ),
            stdio.request(
                {"jsonrpc": "2.0", "id": 102, "method": "tools/call", "params": {"name": "read_file", "arguments": {"path": "b.py", "delay": 0.0, "label": "fast_two"}}}
            ),
        )
        assert r1["id"] == 101
        assert r1["result"]["content"][0]["text"] == "slow_one"
        assert r2["id"] == 102
        assert r2["result"]["content"][0]["text"] == "fast_two"
    finally:
        await stdio.stop()


@pytest.mark.asyncio
async def test_http_proxy_sse_response_and_mcp_headers():
    """HTTPMCPProxy must send MCP-Protocol-Version header and parse text/event-stream SSE responses."""
    seen_headers: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(request.headers))
        body = json.loads(request.content.decode("utf-8"))
        req_id = body.get("id")
        sse_payload = (
            "event: message\n"
            f'data: {json.dumps({"jsonrpc": "2.0", "method": "notifications/progress", "params": {"progress": 1}})}\n\n'
            "event: message\n"
            f'data: {json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": "sse_ok"}]}})}\n\n'
        )
        return httpx.Response(
            200,
            text=sse_payload,
            headers={"content-type": "text/event-stream", "mcp-session-id": "sess-42"},
        )

    engine = CacheEngine(strategy=CacheStrategy.DEPCACHE)
    mcp_proxy = MCPProxy(engine, server_id="http_srv")
    http_proxy = HTTPMCPProxy(mcp_proxy, "https://mcp.example/rpc")
    await http_proxy._client.aclose()
    http_proxy._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    try:
        r1 = await http_proxy.request(
            {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "get_issue", "arguments": {"issue_id": 5}}}
        )
        assert r1["id"] == 7
        assert r1["result"]["content"][0]["text"] == "sse_ok"
        assert http_proxy.session_id == "sess-42"
        assert seen_headers[0].get("mcp-protocol-version") == MCP_PROTOCOL_VERSION
        assert "text/event-stream" in seen_headers[0].get("accept", "")

        # Second identical call hits cache without another HTTP request
        r2 = await http_proxy.request(
            {"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "get_issue", "arguments": {"issue_id": 5}}}
        )
        assert r2["id"] == 8
        assert r2["result"]["content"][0]["text"] == "sse_ok"
        assert len(seen_headers) == 1
    finally:
        await http_proxy.close()


def test_classifier_registry_is_server_scoped() -> None:
    """Two servers exposing the same tool name must never overwrite or leak metadata/trust."""
    clf = ToolClassifier(trusted_servers={"server_a"})

    # Server A (trusted) registers opaque_op as read-only and shared_tool as read-only
    clf.register_tools(
        [
            {"name": "opaque_op", "annotations": {"readOnlyHint": True}},
            {"name": "read_data", "annotations": {"readOnlyHint": True}},
        ],
        server_id="server_a",
    )
    # Server B (untrusted) registers opaque_op as read-only and read_data as destructive
    clf.register_tools(
        [
            {"name": "opaque_op", "annotations": {"readOnlyHint": True}},
            {"name": "read_data", "annotations": {"destructiveHint": True}},
        ],
        server_id="server_b",
    )

    # Server A keeps its trusted READ classification; Server B is isolated
    assert clf.classify_call("opaque_op", server_id="server_a") == ToolClass.READ
    assert clf.classify_call("opaque_op", server_id="server_b") == ToolClass.MUTATE_GLOBAL
    assert clf.classify_call("read_data", server_id="server_a") == ToolClass.READ
    assert clf.classify_call("read_data", server_id="server_b") == ToolClass.MUTATE

    # Unregistered server C must not inherit Server A or Server B metadata
    assert clf.get_metadata("read_data", server_id="server_a") is not None
    assert clf.get_metadata("read_data", server_id="server_b") is not None
    assert clf.get_metadata("read_data", server_id="server_c") is None
    assert clf.classify_call("opaque_op", server_id="server_c") == ToolClass.MUTATE_GLOBAL


def test_server_input_schemas_and_live_normalization() -> None:
    """All benchmark server tool schemas carry root type='object' and runner_live normalizes missing ones."""
    from bench.runner_live import _normalize_input_schema
    from bench.servers.fs_server import FilesystemMCPServer
    from bench.servers.rest_server import RESTIssueTrackerMCPServer
    from bench.servers.sqlite_server import SQLiteMCPServer

    for srv_cls in (FilesystemMCPServer, SQLiteMCPServer, RESTIssueTrackerMCPServer):
        for tool in srv_cls.TOOLS:
            schema = tool["inputSchema"]
            assert schema.get("type") == "object", f"{srv_cls.__name__}.{tool['name']} missing type=object"
            assert "properties" in schema

    normalized = _normalize_input_schema({"properties": {"path": {"type": "string"}}})
    assert normalized["type"] == "object"
    assert "path" in normalized["properties"]


def test_mutation_overrides_volatile_tokens() -> None:
    """Mutating verbs, destructive annotations, and SQL DML must override volatile tokens."""
    clf = ToolClassifier()
    for tool_name in ("update_timestamp", "delete_random_file", "set_health_status", "update_metrics"):
        assert clf.classify_call(tool_name) == ToolClass.MUTATE, f"{tool_name} must be MUTATE"

    # Destructive hint on a volatile-named tool must also be MUTATE
    clf.register_tools([{"name": "ping_node", "annotations": {"destructiveHint": True}}], server_id="s1")
    assert clf.classify_call("ping_node", server_id="s1") == ToolClass.MUTATE

    # Pure volatile read tools remain VOLATILE
    for tool_name in ("get_current_time", "generate_uuid", "health_check", "random_sample"):
        assert clf.classify_call(tool_name) == ToolClass.VOLATILE

    # SQL DML containing volatile functions stays MUTATE even on a volatile-named SQL tool
    assert (
        clf.classify_call("run_sql_timestamp", {"sql": "INSERT INTO audit_logs VALUES (CURRENT_TIMESTAMP)"})
        == ToolClass.MUTATE
    )
    assert clf.classify_call("run_sql_timestamp", {"sql": "SELECT RANDOM()"}) == ToolClass.VOLATILE


@pytest.mark.asyncio
async def test_cache_engine_update_timestamp_invalidates_primed_read(tmp_path: Path) -> None:
    """Primed read must be invalidated when update_timestamp mutates the same resource."""
    f = tmp_path / "record.txt"
    f.write_text("v1", encoding="utf-8")
    engine = CacheEngine(strategy=CacheStrategy.DEPCACHE, uri_extractor=ResourceURIExtractor(base_dir=tmp_path))

    async def upstream_read() -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": f.read_text(encoding="utf-8")}]}}

    async def upstream_touch() -> dict[str, Any]:
        f.write_text("v2", encoding="utf-8")
        return {"jsonrpc": "2.0", "id": 2, "result": {"content": [{"type": "text", "text": "touched"}]}}

    r1 = await engine.execute_call("fs", "read_file", {"path": str(f)}, upstream_read)
    assert engine.last_event is not None and engine.last_event.cache_status == "MISS"
    assert r1["result"]["content"][0]["text"] == "v1"

    r2 = await engine.execute_call("fs", "read_file", {"path": str(f)}, upstream_read)
    assert engine.last_event is not None and engine.last_event.cache_status == "HIT"
    assert r2["result"]["content"][0]["text"] == "v1"

    await engine.execute_call("fs", "update_timestamp", {"path": str(f)}, upstream_touch)
    assert engine.last_event is not None and engine.last_event.tool_class == ToolClass.MUTATE
    assert engine.last_event.evicted_count >= 1
    assert engine.stats()["cache_size"] == 0

    r3 = await engine.execute_call("fs", "read_file", {"path": str(f)}, upstream_read)
    assert engine.last_event is not None and engine.last_event.cache_status == "MISS"
    assert r3["result"]["content"][0]["text"] == "v2"


def test_sql_parsing_never_downgrades_static_mutate() -> None:
    """Destructive/negative annotations and mutating verbs must never be downgraded by SQL SELECT parsing."""
    clf = ToolClassifier()
    clf.register_tools(
        [
            {
                "name": "run_sql",
                "annotations": {"destructiveHint": True},
                "inputSchema": {"type": "object", "properties": {"sql": {"type": "string"}}},
            }
        ],
        server_id="srv_destr",
    )
    clf.register_tools(
        [
            {
                "name": "run_sql",
                "annotations": {"readOnlyHint": False},
                "inputSchema": {"type": "object", "properties": {"sql": {"type": "string"}}},
            }
        ],
        server_id="srv_ro_false",
    )
    clf.register_tools(
        [
            {
                "name": "run_sql",
                "inputSchema": {"type": "object", "properties": {"sql": {"type": "string"}}},
            }
        ],
        server_id="srv_normal",
    )

    select_args = {"sql": "SELECT * FROM users;"}
    # 1. run_sql with destructiveHint=True + SELECT -> MUTATE
    assert clf.classify_call("run_sql", select_args, server_id="srv_destr") == ToolClass.MUTATE
    # 2. run_sql with readOnlyHint=False + SELECT -> MUTATE
    assert clf.classify_call("run_sql", select_args, server_id="srv_ro_false") == ToolClass.MUTATE
    # 3. update_sql (mutating verb) + SELECT -> MUTATE
    assert clf.classify_call("update_sql", select_args, server_id="srv_normal") == ToolClass.MUTATE
    # 4. normal run_sql + SELECT -> READ
    assert clf.classify_call("run_sql", select_args, server_id="srv_normal") == ToolClass.READ


# ---------------------------------------------------------------------------
# Consolidated Final Audit Regressions (v1.4.4)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_multipath_fs_read_preserves_argument_order_and_keys(tmp_path: Path):
    """Swapping source and destination in a multi-path read must NOT collide in cache keys."""
    (tmp_path / "A.txt").write_text("alpha", encoding="utf-8")
    (tmp_path / "B.txt").write_text("beta", encoding="utf-8")
    clf = ToolClassifier(trusted_servers={"fs"})
    clf.register_tools([{"name": "diff_files", "annotations": {"readOnlyHint": True}}], server_id="fs")
    engine = CacheEngine(
        strategy=CacheStrategy.DEPCACHE,
        classifier=clf,
        uri_extractor=ResourceURIExtractor(base_dir=tmp_path),
    )
    calls = 0

    async def diff_ab() -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {"jsonrpc": "2.0", "id": calls, "result": {"content": [{"type": "text", "text": "A->B"}]}}

    async def diff_ba() -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {"jsonrpc": "2.0", "id": calls, "result": {"content": [{"type": "text", "text": "B->A"}]}}

    r1 = await engine.execute_call("fs", "diff_files", {"source": "A.txt", "destination": "B.txt"}, diff_ab)
    r2 = await engine.execute_call("fs", "diff_files", {"source": "B.txt", "destination": "A.txt"}, diff_ba)
    r3 = await engine.execute_call("fs", "diff_files", {"source": "./A.txt", "destination": "./B.txt"}, diff_ab)

    assert r1["result"]["content"][0]["text"] == "A->B"
    assert r2["result"]["content"][0]["text"] == "B->A"
    assert r3["result"]["content"][0]["text"] == "A->B"
    assert calls == 2  # r1 MISS, r2 MISS (distinct key), r3 HIT (alias of r1)
    assert engine.hits == 1


@pytest.mark.asyncio
async def test_failed_mutation_is_error_still_invalidates_cached_read(tmp_path: Path):
    """A mutation returning isError=True after partial state change must still invalidate cached entries."""
    engine = CacheEngine(
        strategy=CacheStrategy.DEPCACHE,
        uri_extractor=ResourceURIExtractor(base_dir=tmp_path),
    )
    state = {"val": "v1"}

    async def read_fn() -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": state["val"]}]}}

    async def partial_error_write() -> dict[str, Any]:
        state["val"] = "v2_partial"
        return {
            "jsonrpc": "2.0",
            "id": 2,
            "result": {"isError": True, "content": [{"type": "text", "text": "disk quota warning"}]},
        }

    r1 = await engine.execute_call("fs", "read_file", {"path": "x.txt"}, read_fn)
    assert r1["result"]["content"][0]["text"] == "v1"
    r2 = await engine.execute_call("fs", "read_file", {"path": "x.txt"}, read_fn)
    assert engine.last_event is not None and engine.last_event.cache_status == "HIT"

    err_resp = await engine.execute_call("fs", "write_file", {"path": "x.txt", "content": "v2"}, partial_error_write)
    assert err_resp["result"]["isError"] is True
    assert engine.stats()["cache_size"] == 0

    r3 = await engine.execute_call("fs", "read_file", {"path": "x.txt"}, read_fn)
    assert engine.last_event is not None and engine.last_event.cache_status == "MISS"
    assert r3["result"]["content"][0]["text"] == "v2_partial"


@pytest.mark.asyncio
async def test_raising_mutation_still_invalidates_cached_read(tmp_path: Path):
    """A mutation raising an exception after partial state change must still invalidate cached entries."""
    engine = CacheEngine(
        strategy=CacheStrategy.DEPCACHE,
        uri_extractor=ResourceURIExtractor(base_dir=tmp_path),
    )
    state = {"val": "v1"}

    async def read_fn() -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": state["val"]}]}}

    async def partial_raising_write() -> dict[str, Any]:
        state["val"] = "v2_after_crash"
        raise RuntimeError("upstream connection reset after write")

    await engine.execute_call("fs", "read_file", {"path": "y.txt"}, read_fn)
    await engine.execute_call("fs", "read_file", {"path": "y.txt"}, read_fn)
    assert engine.hits == 1

    with pytest.raises(RuntimeError, match="connection reset"):
        await engine.execute_call("fs", "write_file", {"path": "y.txt", "content": "v2"}, partial_raising_write)

    assert engine.stats()["cache_size"] == 0
    r3 = await engine.execute_call("fs", "read_file", {"path": "y.txt"}, read_fn)
    assert engine.last_event is not None and engine.last_event.cache_status == "MISS"
    assert r3["result"]["content"][0]["text"] == "v2_after_crash"


@pytest.mark.asyncio
async def test_directory_copy_invalidates_cached_descendant_files(tmp_path: Path):
    """copy_dir, copy_directory, and copying into an existing directory must invalidate child reads."""
    (tmp_path / "src").mkdir()
    (tmp_path / "dst").mkdir()
    (tmp_path / "dst" / "child.txt").write_text("old", encoding="utf-8")

    ext = ResourceURIExtractor(base_dir=tmp_path)
    assert ext.extract("copy_dir", {"src": "src", "dst": "dst"}).is_directory_op is True
    assert ext.extract("copy_directory", {"source": "src", "destination": "dst"}).is_directory_op is True
    assert ext.extract("copy_file", {"src": "src/a.txt", "dst": "dst"}).is_directory_op is True

    engine = CacheEngine(strategy=CacheStrategy.DEPCACHE, uri_extractor=ext)
    version = {"v": "old"}

    async def read_child() -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": version["v"]}]}}

    async def do_copy() -> dict[str, Any]:
        version["v"] = "overwritten"
        return {"jsonrpc": "2.0", "id": 2, "result": {"content": [{"type": "text", "text": "copied"}]}}

    await engine.execute_call("fs", "read_file", {"path": "dst/child.txt"}, read_child)
    await engine.execute_call("fs", "read_file", {"path": "dst/child.txt"}, read_child)
    assert engine.hits == 1

    await engine.execute_call("fs", "copy_directory", {"source": "src", "destination": "dst"}, do_copy)
    assert engine.stats()["cache_size"] == 0

    r_fresh = await engine.execute_call("fs", "read_file", {"path": "dst/child.txt"}, read_child)
    assert engine.last_event is not None and engine.last_event.cache_status == "MISS"
    assert r_fresh["result"]["content"][0]["text"] == "overwritten"


@pytest.mark.asyncio
async def test_rest_collection_bulk_update_and_delete_invalidate_cached_items():
    """Bulk/collection-wide REST mutations must invalidate individually cached item reads."""
    engine = CacheEngine(strategy=CacheStrategy.DEPCACHE)
    state = {"title": "v1"}

    async def get_issue_12() -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": state["title"]}]}}

    async def bulk_update() -> dict[str, Any]:
        state["title"] = "v2_bulk"
        return {"jsonrpc": "2.0", "id": 2, "result": {"content": [{"type": "text", "text": "ok"}]}}

    async def bulk_delete() -> dict[str, Any]:
        state["title"] = "v3_deleted"
        return {"jsonrpc": "2.0", "id": 3, "result": {"content": [{"type": "text", "text": "ok"}]}}

    # 1. Cache get_issue(12)
    r1 = await engine.execute_call("rest", "get_issue", {"issue_id": 12}, get_issue_12)
    assert r1["result"]["content"][0]["text"] == "v1"
    await engine.execute_call("rest", "get_issue", {"issue_id": 12}, get_issue_12)
    assert engine.hits == 1

    # 2. Bulk update collection -> must invalidate issue 12
    await engine.execute_call("rest", "bulk_update_issues", {"collection": "issues"}, bulk_update)
    r2 = await engine.execute_call("rest", "get_issue", {"issue_id": 12}, get_issue_12)
    assert engine.last_event is not None and engine.last_event.cache_status == "MISS"
    assert r2["result"]["content"][0]["text"] == "v2_bulk"

    # 3. Collection-wide delete -> must invalidate issue 12
    await engine.execute_call("rest", "delete_issues", {"collection": "issues"}, bulk_delete)
    r3 = await engine.execute_call("rest", "get_issue", {"issue_id": 12}, get_issue_12)
    assert engine.last_event is not None and engine.last_event.cache_status == "MISS"
    assert r3["result"]["content"][0]["text"] == "v3_deleted"

    # 4. REST URIs are namespaced by server_id so separate REST servers do not over-invalidate
    ext = ResourceURIExtractor()
    u_a = ext.extract("get_issue", {"issue_id": 12}, server_id="jira")
    u_b = ext.extract("get_issue", {"issue_id": 12}, server_id="github")
    assert u_a.exact_uris == {"api://jira/issues/12"}
    assert u_b.exact_uris == {"api://github/issues/12"}


def test_fs_server_sandbox_blocks_traversal_sibling_prefix_and_symlinks(tmp_path: Path):
    """FilesystemMCPServer._safe_path must reject ../ traversal, prefix-sibling dirs, and external symlinks."""
    from bench.servers.fs_server import FilesystemMCPServer

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "ok.txt").write_text("safe", encoding="utf-8")

    sibling_evil = tmp_path / "workspace_evil"
    sibling_evil.mkdir()
    secret = sibling_evil / "secret.txt"
    secret.write_text("top-secret", encoding="utf-8")

    symlink_escape = workspace / "escape_link.txt"
    symlink_escape.symlink_to(secret)

    srv = FilesystemMCPServer(root_dir=workspace)
    assert srv._safe_path("ok.txt") == (workspace / "ok.txt").resolve()

    with pytest.raises(ValueError, match="escapes workspace root"):
        srv._safe_path("../workspace_evil/secret.txt")
    with pytest.raises(ValueError, match="escapes workspace root"):
        srv._safe_path(str(secret))
    with pytest.raises(ValueError, match="escapes workspace root"):
        srv._safe_path("escape_link.txt")


def test_parse_sse_jsonrpc_requires_exact_id_match():
    """_parse_sse_jsonrpc must raise instead of returning a notification or wrong-ID payload."""
    from depcache_mcp.protocol import _parse_sse_jsonrpc

    sse_body = (
        'event: message\n'
        'data: {"jsonrpc": "2.0", "method": "notifications/message", "params": {"info": "log"}}\n\n'
        'event: message\n'
        'data: {"jsonrpc": "2.0", "id": 999, "result": {"content": [{"type": "text", "text": "wrong"}]}}\n\n'
    )
    with pytest.raises(ValueError, match="matching id=42"):
        _parse_sse_jsonrpc(sse_body, req_id=42)

    matched = _parse_sse_jsonrpc(sse_body, req_id=999)
    assert matched["id"] == 999


@pytest.mark.asyncio
async def test_stdio_proxy_drains_noisy_stderr_without_deadlock(tmp_path: Path):
    """A verbose upstream server writing >128 KB to stderr before responding must not deadlock StdioMCPProxy."""
    import sys
    from depcache_mcp.protocol import MCPProxy, StdioMCPProxy

    noisy_server = tmp_path / "noisy_mcp.py"
    noisy_server.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    sys.stderr.write('X' * 200_000 + '\\n')\n"
        "    sys.stderr.flush()\n"
        "    resp = {'jsonrpc': '2.0', 'id': msg.get('id'), 'result': {'content': [{'type': 'text', 'text': 'alive'}]}}\n"
        "    sys.stdout.write(json.dumps(resp) + '\\n')\n"
        "    sys.stdout.flush()\n",
        encoding="utf-8",
    )

    engine = CacheEngine(strategy=CacheStrategy.DEPCACHE)
    proxy = StdioMCPProxy(MCPProxy(engine, server_id="noisy"), [sys.executable, str(noisy_server)])
    await proxy.start()
    try:
        resp = await asyncio.wait_for(
            proxy.request({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "read_file", "arguments": {"path": "a.txt"}}}),
            timeout=5.0,
        )
        assert resp["result"]["content"][0]["text"] == "alive"
    finally:
        await proxy.stop()


@pytest.mark.asyncio
async def test_overlapping_inflight_mutation_and_post_completion_freshness(tmp_path: Path):
    """Completed-write coherence (Theorem 1): reads after mutation completion never return stale values."""
    engine = CacheEngine(
        strategy=CacheStrategy.DEPCACHE,
        uri_extractor=ResourceURIExtractor(base_dir=tmp_path),
    )
    state = {"val": "v1"}
    write_started = asyncio.Event()
    allow_write_finish = asyncio.Event()

    async def read_up() -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": state["val"]}]}}

    async def slow_write() -> dict[str, Any]:
        write_started.set()
        await allow_write_finish.wait()
        state["val"] = "v2"
        return {"jsonrpc": "2.0", "id": 2, "result": {"content": [{"type": "text", "text": "written"}]}}

    # Populate cache with v1
    r0 = await engine.execute_call("fs", "read_file", {"path": "doc.txt"}, read_up)
    assert r0["result"]["content"][0]["text"] == "v1"

    # Start an overlapping mutation that has not completed yet
    write_task = asyncio.create_task(
        engine.execute_call("fs", "write_file", {"path": "doc.txt", "content": "v2"}, slow_write)
    )
    await write_started.wait()

    # Concurrent read overlapping the in-flight mutation linearizes before write completion (v1 hit)
    r_overlap = await engine.execute_call("fs", "read_file", {"path": "doc.txt"}, read_up)
    assert r_overlap["result"]["content"][0]["text"] == "v1"
    assert engine.last_event is not None and engine.last_event.cache_status == "HIT"

    # Finish the mutation; subsequent read after completion (t_h > t_m^end) must miss and observe v2
    allow_write_finish.set()
    await write_task

    r_after = await engine.execute_call("fs", "read_file", {"path": "doc.txt"}, read_up)
    assert r_after["result"]["content"][0]["text"] == "v2"
    assert engine.last_event is not None and engine.last_event.cache_status == "MISS"


@pytest.mark.asyncio
async def test_http_proxy_json_response_rejects_mismatched_id():
    """HTTPMCPProxy.send_upstream must reject JSON responses with mismatched JSON-RPC id or non-object body."""
    def wrong_id_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"jsonrpc": "2.0", "id": 19, "result": {"content": [{"type": "text", "text": "wrong"}]}},
            headers={"content-type": "application/json"},
        )

    engine = CacheEngine(strategy=CacheStrategy.DEPCACHE)
    http_proxy = HTTPMCPProxy(MCPProxy(engine, server_id="http_srv"), "https://mcp.example/rpc")
    await http_proxy._client.aclose()
    http_proxy._client = httpx.AsyncClient(transport=httpx.MockTransport(wrong_id_handler))
    try:
        with pytest.raises(ValueError, match="does not match request id=15"):
            await http_proxy.send_upstream(
                {"jsonrpc": "2.0", "id": 15, "method": "tools/call", "params": {"name": "get_issue", "arguments": {"issue_id": 1}}}
            )
    finally:
        await http_proxy.close()

    def list_body_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=["not", "an", "object"], headers={"content-type": "application/json"})

    http_proxy2 = HTTPMCPProxy(MCPProxy(engine, server_id="http_srv"), "https://mcp.example/rpc")
    await http_proxy2._client.aclose()
    http_proxy2._client = httpx.AsyncClient(transport=httpx.MockTransport(list_body_handler))
    try:
        with pytest.raises(ValueError, match="must be a JSON object"):
            await http_proxy2.send_upstream(
                {"jsonrpc": "2.0", "id": 16, "method": "tools/call", "params": {"name": "get_issue", "arguments": {"issue_id": 1}}}
            )
    finally:
        await http_proxy2.close()


@pytest.mark.asyncio
async def test_http_proxy_rejects_202_or_empty_for_id_request_allows_notification():
    """HTTP 202 / empty body must fail for ID-bearing JSON-RPC requests but succeed for notifications (id=None)."""
    def accepted_empty_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(202, content=b"")

    engine = CacheEngine(strategy=CacheStrategy.DEPCACHE)
    http_proxy = HTTPMCPProxy(MCPProxy(engine, server_id="http_srv"), "https://mcp.example/rpc")
    await http_proxy._client.aclose()
    http_proxy._client = httpx.AsyncClient(transport=httpx.MockTransport(accepted_empty_handler))
    try:
        with pytest.raises(ValueError, match="status 202 with empty body for JSON-RPC request id=21"):
            await http_proxy.send_upstream(
                {"jsonrpc": "2.0", "id": 21, "method": "tools/call", "params": {"name": "get_issue", "arguments": {"issue_id": 1}}}
            )

        notif_resp = await http_proxy.send_upstream(
            {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}
        )
        assert notif_resp == {"jsonrpc": "2.0", "id": None, "result": None}
    finally:
        await http_proxy.close()
