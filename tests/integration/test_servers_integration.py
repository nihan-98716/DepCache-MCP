"""Phase 2+ integration tests: 3 live local MCP servers x 5 strategies with Shadow-Oracle verification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from bench.oracle import ShadowOracleHarness
from bench.servers import FilesystemMCPServer, RESTIssueTrackerMCPServer, SQLiteMCPServer
from depcache_mcp import CacheEngine, CacheStrategy, MCPProxy, ResourceURIExtractor

REQUIRED_JSONL_FIELDS = {
    "task_id",
    "strategy",
    "server_id",
    "turn",
    "tool",
    "cache_status",
    "stale_flag",
    "upstream_ms",
    "proxy_ms",
    "total_ms",
    "tokens_est",
}


async def _run_fs_workload(tmp_path: Path, strategy: CacheStrategy, log_path: Path) -> dict[str, Any]:
    server = FilesystemMCPServer(tmp_path / f"repo_{strategy.value}")
    server.reset()
    engine = CacheEngine(
        strategy=strategy,
        ttl_seconds=60.0,
        uri_extractor=ResourceURIExtractor(base_dir=server.root_dir),
    )
    proxy = MCPProxy(engine, server_id="fs")
    oracle = ShadowOracleHarness(proxy, server.handle_request, log_path=log_path)
    await oracle.initialize_and_list_tools()

    steps = [
        ("read_file", {"path": "src/auth.py"}),
        ("read_file", {"path": "src/config.py"}),
        ("list_dir", {"path": "src"}),
        ("write_file", {"path": "src/auth.py", "content": "def verify_token(t): return True\n"}),
        ("write_file", {"path": "src/new_helper.py", "content": "HELPER = 1\n"}),
        ("read_file", {"path": "src/auth.py"}),
        ("list_dir", {"path": "src"}),
        ("read_file", {"path": "src/config.py"}),
        ("read_file", {"path": "tests/test_mod_0.py"}),
        ("read_file", {"path": "tests/test_mod_0.py"}),
    ]
    for turn, (tool, args) in enumerate(steps, start=1):
        await oracle.call_tool(tool, args, task_id="fs_integ_1", turn=turn)

    return oracle.summary()


async def test_filesystem_server_all_5_strategies(tmp_path: Path):
    log_path = tmp_path / "fs_integ.jsonl"
    results = {}
    for strat in CacheStrategy:
        results[strat] = await _run_fs_workload(tmp_path, strat, log_path)

    # Naive-TTL MUST trigger stale reads on modified auth.py and list_dir("src")
    assert results[CacheStrategy.NAIVE_TTL]["stale_reads"] >= 2

    # DepCache, DepCache-Adaptive, Flush-All & No-Cache MUST have 0 stale reads
    assert results[CacheStrategy.DEPCACHE]["stale_reads"] == 0
    assert results[CacheStrategy.DEPCACHE_ADAPTIVE]["stale_reads"] == 0
    assert results[CacheStrategy.FLUSH_ALL]["stale_reads"] == 0
    assert results[CacheStrategy.NO_CACHE]["stale_reads"] == 0

    # DepCache-MCP MUST retain src/config.py hit + test_mod_0.py hit (strictly higher than Flush-All)
    assert results[CacheStrategy.DEPCACHE]["hit_rate"] > results[CacheStrategy.FLUSH_ALL]["hit_rate"]
    assert results[CacheStrategy.DEPCACHE]["hits"] == 2
    assert results[CacheStrategy.FLUSH_ALL]["hits"] == 1

    # DepCache-Adaptive skips sub-ms local FS admissions (fewer admissions than static DepCache)
    assert results[CacheStrategy.DEPCACHE_ADAPTIVE]["admissions"] < results[CacheStrategy.DEPCACHE]["admissions"]

    # Validate JSONL schema integrity (10 steps x 5 strategies = 50 records)
    lines = [json.loads(l) for l in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 50
    for row in lines:
        assert REQUIRED_JSONL_FIELDS.issubset(row.keys())


async def _run_sqlite_workload(tmp_path: Path, strategy: CacheStrategy, log_path: Path) -> dict[str, Any]:
    server = SQLiteMCPServer(tmp_path / f"db_{strategy.value}.sqlite")
    server.reset()
    engine = CacheEngine(strategy=strategy, ttl_seconds=60.0)
    proxy = MCPProxy(engine, server_id="sqlite")
    oracle = ShadowOracleHarness(proxy, server.handle_request, log_path=log_path)
    await oracle.initialize_and_list_tools()

    steps = [
        ("run_sql", {"sql": "SELECT * FROM users WHERE id <= 5"}),
        ("run_sql", {"sql": "SELECT * FROM products WHERE id <= 5"}),
        ("run_sql", {"sql": "SELECT u.name, o.status FROM users u JOIN orders o ON u.id = o.user_id WHERE o.id = 2"}),
        ("run_sql", {"sql": "UPDATE orders SET status = 'delivered' WHERE id = 2"}),
        ("run_sql", {"sql": "SELECT u.name, o.status FROM users u JOIN orders o ON u.id = o.user_id WHERE o.id = 2"}),
        ("run_sql", {"sql": "SELECT * FROM users WHERE id <= 5"}),
        ("run_sql", {"sql": "SELECT * FROM products WHERE id <= 5"}),
    ]
    for turn, (tool, args) in enumerate(steps, start=1):
        await oracle.call_tool(tool, args, task_id="sql_integ_1", turn=turn)

    return oracle.summary()


async def test_sqlite_server_all_5_strategies(tmp_path: Path):
    log_path = tmp_path / "sql_integ.jsonl"
    results = {}
    for strat in CacheStrategy:
        results[strat] = await _run_sqlite_workload(tmp_path, strat, log_path)

    assert results[CacheStrategy.NAIVE_TTL]["stale_reads"] >= 1
    assert results[CacheStrategy.DEPCACHE]["stale_reads"] == 0
    assert results[CacheStrategy.DEPCACHE_ADAPTIVE]["stale_reads"] == 0
    assert results[CacheStrategy.FLUSH_ALL]["stale_reads"] == 0

    # DepCache keeps users + products hot (2 hits); Flush-All wipes everything (0 hits)
    assert results[CacheStrategy.DEPCACHE]["hits"] == 2
    assert results[CacheStrategy.FLUSH_ALL]["hits"] == 0
    assert results[CacheStrategy.DEPCACHE]["hit_rate"] > results[CacheStrategy.FLUSH_ALL]["hit_rate"]


async def _run_rest_workload(tmp_path: Path, strategy: CacheStrategy, log_path: Path) -> dict[str, Any]:
    server = RESTIssueTrackerMCPServer(
        tmp_path / f"rest_{strategy.value}.sqlite",
        min_latency_ms=20.0,
        max_latency_ms=30.0,
        seed=42,
    )
    server.reset()
    engine = CacheEngine(strategy=strategy, ttl_seconds=60.0)
    proxy = MCPProxy(engine, server_id="rest")

    async def fast_oracle_send(msg: dict[str, Any]) -> dict[str, Any]:
        return await server.handle_request(msg, skip_latency=True)

    oracle = ShadowOracleHarness(proxy, server.handle_request, oracle_send=fast_oracle_send, log_path=log_path)
    await oracle.initialize_and_list_tools()

    steps = [
        ("get_issue", {"issue_id": 1}),
        ("get_issue", {"issue_id": 2}),
        ("list_issues", {"status": "open"}),
        ("update_issue", {"issue_id": 1, "status": "closed"}),
        ("get_issue", {"issue_id": 1}),
        ("list_issues", {"status": "open"}),
        ("get_issue", {"issue_id": 2}),
    ]
    for turn, (tool, args) in enumerate(steps, start=1):
        await oracle.call_tool(tool, args, task_id="rest_integ_1", turn=turn)

    return oracle.summary()


async def test_rest_server_all_5_strategies_and_latency_savings(tmp_path: Path):
    log_path = tmp_path / "rest_integ.jsonl"
    results = {}
    for strat in CacheStrategy:
        results[strat] = await _run_rest_workload(tmp_path, strat, log_path)

    # Naive-TTL serves stale get_issue(1) and stale list_issues(open)
    assert results[CacheStrategy.NAIVE_TTL]["stale_reads"] == 2
    assert results[CacheStrategy.DEPCACHE]["stale_reads"] == 0
    assert results[CacheStrategy.DEPCACHE_ADAPTIVE]["stale_reads"] == 0
    assert results[CacheStrategy.FLUSH_ALL]["stale_reads"] == 0

    # Both DepCache and DepCache-Adaptive keep get_issue(2) hot and cut latency vs No-Cache
    assert results[CacheStrategy.DEPCACHE]["hits"] == 1
    assert results[CacheStrategy.DEPCACHE_ADAPTIVE]["hits"] == 1
    assert results[CacheStrategy.FLUSH_ALL]["hits"] == 0
    assert results[CacheStrategy.DEPCACHE]["total_latency_ms"] < results[CacheStrategy.NO_CACHE]["total_latency_ms"]
    assert (
        results[CacheStrategy.DEPCACHE_ADAPTIVE]["total_latency_ms"]
        < results[CacheStrategy.NO_CACHE]["total_latency_ms"]
    )


async def test_automatic_workspace_and_db_reset_between_runs(tmp_path: Path):
    fs_srv = FilesystemMCPServer(tmp_path / "reset_repo")
    fs_srv.reset()
    await fs_srv.handle_request(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": "src/auth.py", "content": "MUTATED"}}}
    )
    fs_srv.reset()
    r = await fs_srv.handle_request(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "read_file", "arguments": {"path": "src/auth.py"}}}
    )
    assert "verify_token" in r["result"]["content"][0]["text"]

    sql_srv = SQLiteMCPServer(tmp_path / "reset.sqlite")
    sql_srv.reset()
    await sql_srv.handle_request(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "run_sql", "arguments": {"sql": "DELETE FROM users"}}}
    )
    sql_srv.reset()
    r_sql = await sql_srv.handle_request(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "run_sql", "arguments": {"sql": "SELECT COUNT(*) AS c FROM users"}}}
    )
    assert json.loads(r_sql["result"]["content"][0]["text"])[0]["c"] == 20
