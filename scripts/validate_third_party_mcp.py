"""End-to-end validation of DepCache-MCP against real third-party MCP servers."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sqlite3
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from depcache_mcp.cache_engine import CacheEngine, CacheStrategy
from depcache_mcp.classifier import ToolClassifier
from depcache_mcp.uri_extractor import ResourceURIExtractor
from depcache_mcp.protocol import MCPProxy, StdioMCPProxy

STRATEGIES: list[CacheStrategy] = [
    CacheStrategy.NO_CACHE,
    CacheStrategy.NAIVE_TTL,
    CacheStrategy.FLUSH_ALL,
    CacheStrategy.DEPCACHE,
    CacheStrategy.DEPCACHE_ADAPTIVE,
]


def _npx_cmd() -> str:
    return shutil.which("npx.cmd") or shutil.which("npx") or "npx"


def _uvx_cmd() -> str:
    return shutil.which("uvx") or "uvx"


def _seed_sqlite_db(db_path: Path) -> None:
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE artists (artist_id INTEGER PRIMARY KEY, name TEXT NOT NULL);
        CREATE TABLE albums (album_id INTEGER PRIMARY KEY, title TEXT NOT NULL, artist_id INTEGER NOT NULL);
        CREATE TABLE tracks (track_id INTEGER PRIMARY KEY, name TEXT NOT NULL, album_id INTEGER NOT NULL, unit_price REAL NOT NULL);
        CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, first_name TEXT NOT NULL, last_name TEXT NOT NULL, email TEXT NOT NULL);
        CREATE TABLE invoices (invoice_id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL, total REAL NOT NULL);

        INSERT INTO artists VALUES (1, 'Original Artist'), (2, 'Second Artist');
        INSERT INTO albums VALUES (1, 'First Album', 1), (2, 'Second Album', 2);
        INSERT INTO tracks VALUES (1, 'Track One', 1, 0.99), (2, 'Track Two', 2, 1.29);
        INSERT INTO customers VALUES (1, 'Ada', 'Lovelace', 'ada@example.com'), (2, 'Alan', 'Turing', 'alan@example.com');
        INSERT INTO invoices VALUES (1, 1, 9.99), (2, 2, 14.99);
        """
    )
    conn.commit()
    conn.close()


async def _rpc(
    stdio_proxy: StdioMCPProxy,
    proxy: MCPProxy,
    req_id: int,
    method: str,
    params: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], float]:
    msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        msg["params"] = params
    t0 = time.perf_counter()
    resp = await asyncio.wait_for(
        proxy.handle_message(msg, stdio_proxy.send_upstream),
        timeout=20.0,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return resp, elapsed_ms


def _extract_text(resp: dict[str, Any]) -> str:
    result = resp.get("result", {})
    content = result.get("content", [])
    if isinstance(content, list):
        parts = [c.get("text", "") for c in content if isinstance(c, dict)]
        return "\n".join(parts)
    return json.dumps(result)


async def _audit_tools(
    stdio_proxy: StdioMCPProxy,
    proxy: MCPProxy,
    sample_args_map: dict[str, dict[str, Any]],
    extractor: ResourceURIExtractor | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    init_resp, _ = await _rpc(
        stdio_proxy,
        proxy,
        1,
        "initialize",
        {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "depcache-validator", "version": "1.0.0"},
        },
    )
    server_info = init_resp.get("result", {}).get("serverInfo", {})
    if stdio_proxy._proc and stdio_proxy._proc.stdin:
        notif = json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
        stdio_proxy._proc.stdin.write(notif.encode("utf-8"))
        await stdio_proxy._proc.stdin.drain()
    tools_resp, _ = await _rpc(stdio_proxy, proxy, 2, "tools/list", {})
    tools = tools_resp.get("result", {}).get("tools", [])

    classifier = ToolClassifier()
    classifier.register_tools(tools)
    extractor = extractor or ResourceURIExtractor()
    audit: list[dict[str, Any]] = []
    for t in tools:
        name = t.get("name", "")
        annotations = t.get("annotations")
        sample_args = sample_args_map.get(name, {})
        t_class = classifier.classify_call(name, sample_args)
        uris = extractor.extract(name, sample_args) if sample_args else []
        audit.append(
            {
                "name": name,
                "annotations": annotations,
                "classified_as": t_class.value,
                "sample_args": sample_args,
                "extracted_uris": uris,
            }
        )
    return server_info, audit


async def _run_filesystem_strategy(
    strategy: CacheStrategy,
    base_repo: Path,
    work_root: Path,
) -> dict[str, Any]:
    repo_dir = work_root / f"fs_{strategy.value}"
    if repo_dir.exists():
        shutil.rmtree(repo_dir, ignore_errors=True)
    shutil.copytree(base_repo, repo_dir)

    target_a = str(repo_dir / "README.md")
    target_b = str(repo_dir / "pyproject.toml")
    dir_root = str(repo_dir)
    new_file = str(repo_dir / "__depcache_test_file__.txt")

    engine = CacheEngine(strategy=strategy, ttl_seconds=60.0)
    proxy = MCPProxy(engine)
    cmd = [_npx_cmd(), "-y", "@modelcontextprotocol/server-filesystem", str(repo_dir)]
    stdio_proxy = StdioMCPProxy(proxy, cmd)
    await stdio_proxy.start()
    try:
        sample_map = {
            "read_file": {"path": target_a},
            "read_text_file": {"path": target_a},
            "write_file": {"path": target_a, "content": "x"},
            "edit_file": {"path": target_a, "edits": []},
            "list_directory": {"path": dir_root},
        }
        server_info, audit = await _audit_tools(stdio_proxy, proxy, sample_map)
        tool_names = {t["name"] for t in audit}
        read_tool = "read_text_file" if "read_text_file" in tool_names else "read_file"

        latencies: list[float] = []
        req_id = 10

        async def call(name: str, args: dict[str, Any]) -> tuple[str, bool]:
            nonlocal req_id
            req_id += 1
            before_hits = engine.stats()["hits"]
            resp, ms = await _rpc(stdio_proxy, proxy, req_id, "tools/call", {"name": name, "arguments": args})
            latencies.append(ms)
            is_hit = engine.stats()["hits"] > before_hits
            return _extract_text(resp), is_hit

        # 1-3: Cold reads
        _, h1 = await call(read_tool, {"path": target_a})
        _, h2 = await call(read_tool, {"path": target_b})
        _, h3 = await call("list_directory", {"path": dir_root})

        # 4-6: Warm reads
        _, h4 = await call(read_tool, {"path": target_a})
        _, h5 = await call(read_tool, {"path": target_b})
        _, h6 = await call("list_directory", {"path": dir_root})

        # 7: Mutate Target A
        marker = "DEPCACHE_VALIDATION_MARKER_V2"
        await call("write_file", {"path": target_a, "content": f"# Modified\n{marker}\n"})

        # 8: Post-write read Target A
        txt_a_post, h8 = await call(read_tool, {"path": target_a})
        stale_a = marker not in txt_a_post

        # 9: Post-write read Unrelated B
        _, h9 = await call(read_tool, {"path": target_b})

        # 10: Create new file
        await call("write_file", {"path": new_file, "content": "hello"})

        # 11: Post-write list directory
        dir_post, h11 = await call("list_directory", {"path": dir_root})
        stale_dir = "__depcache_test_file__.txt" not in dir_post

        stale_reads = int(stale_a) + int(stale_dir)
        total_reads = 8
        return {
            "server_info": server_info,
            "audit": audit,
            "strategy": strategy.value,
            "hit_rate": round(engine.stats()["hit_rate"], 4),
            "hits": engine.stats()["hits"],
            "misses": engine.stats()["misses"],
            "stale_reads": stale_reads,
            "stale_read_rate": round(stale_reads / total_reads, 4),
            "unrelated_read_preserved": bool(h9),
            "post_write_target_miss": not h8,
            "post_create_list_miss": not h11,
            "total_latency_ms": round(sum(latencies), 2),
            "median_proxy_ms": round(statistics.median(latencies), 2),
        }
    finally:
        try:
            await asyncio.wait_for(stdio_proxy.stop(), timeout=5.0)
        except asyncio.TimeoutError:
            pass


async def _run_sqlite_strategy(
    strategy: CacheStrategy,
    work_root: Path,
    sql_tools: set[str] | None = None,
) -> dict[str, Any]:
    db_path = work_root / f"chinook_{strategy.value}_{'cfg' if sql_tools else 'zero'}.db"
    _seed_sqlite_db(db_path)

    extractor = ResourceURIExtractor(sql_tools=sql_tools) if sql_tools else ResourceURIExtractor()
    engine = CacheEngine(strategy=strategy, ttl_seconds=60.0, uri_extractor=extractor)
    proxy = MCPProxy(engine)
    cmd = [_uvx_cmd(), "--with", "mcp==1.1.0", "mcp-server-sqlite", "--db-path", str(db_path)]
    stdio_proxy = StdioMCPProxy(proxy, cmd)
    await stdio_proxy.start()
    try:
        sample_map = {
            "read_query": {"query": "SELECT name FROM artists WHERE artist_id = 1"},
            "write_query": {"query": "UPDATE artists SET name = 'Updated Artist' WHERE artist_id = 1"},
            "create_table": {"query": "CREATE TABLE test_audit (id INTEGER PRIMARY KEY, note TEXT)"},
            "list_tables": {},
            "describe_table": {"table_name": "artists"},
        }
        server_info, audit = await _audit_tools(stdio_proxy, proxy, sample_map, extractor=extractor)

        latencies: list[float] = []
        req_id = 10

        async def call(name: str, args: dict[str, Any]) -> tuple[str, bool]:
            nonlocal req_id
            req_id += 1
            before_hits = engine.stats()["hits"]
            resp, ms = await _rpc(stdio_proxy, proxy, req_id, "tools/call", {"name": name, "arguments": args})
            latencies.append(ms)
            is_hit = engine.stats()["hits"] > before_hits
            return _extract_text(resp), is_hit

        q_a = "SELECT name FROM artists WHERE artist_id = 1"
        q_b = "SELECT first_name FROM customers WHERE customer_id = 1"

        # 1-3: Cold reads
        _, h1 = await call("read_query", {"query": q_a})
        _, h2 = await call("read_query", {"query": q_b})
        _, h3 = await call("list_tables", {})

        # 4-6: Warm reads
        _, h4 = await call("read_query", {"query": q_a})
        _, h5 = await call("read_query", {"query": q_b})
        _, h6 = await call("list_tables", {})

        # 7: Mutate Target A
        await call("write_query", {"query": "UPDATE artists SET name = 'Updated Artist' WHERE artist_id = 1"})

        # 8: Post-write read Target A
        res_a_post, h8 = await call("read_query", {"query": q_a})
        stale_a = "Updated Artist" not in res_a_post

        # 9: Post-write read Unrelated B
        _, h9 = await call("read_query", {"query": q_b})

        # 10: Create new table
        await call("create_table", {"query": "CREATE TABLE test_audit (id INTEGER PRIMARY KEY, note TEXT)"})

        # 11: Post-write list tables
        tables_post, h11 = await call("list_tables", {})
        stale_list = "test_audit" not in tables_post

        stale_reads = int(stale_a) + int(stale_list)
        total_reads = 8
        return {
            "server_info": server_info,
            "audit": audit,
            "strategy": strategy.value,
            "hit_rate": round(engine.stats()["hit_rate"], 4),
            "hits": engine.stats()["hits"],
            "misses": engine.stats()["misses"],
            "stale_reads": stale_reads,
            "stale_read_rate": round(stale_reads / total_reads, 4),
            "unrelated_read_preserved": bool(h9),
            "post_write_target_miss": not h8,
            "post_create_list_miss": not h11,
            "total_latency_ms": round(sum(latencies), 2),
            "median_proxy_ms": round(statistics.median(latencies), 2),
        }
    finally:
        try:
            await asyncio.wait_for(stdio_proxy.stop(), timeout=5.0)
        except asyncio.TimeoutError:
            pass


async def main() -> None:
    print("[1/3] Cloning httpx repo...", flush=True)
    with tempfile.TemporaryDirectory(prefix="depcache_3p_") as tmp:
        work_root = Path(tmp)
        base_repo = work_root / "httpx_base"
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/encode/httpx.git", str(base_repo)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        fs_results = []
        for strat in STRATEGIES:
            print(f"[2/3] Running filesystem strategy: {strat.value}", flush=True)
            fs_results.append(await _run_filesystem_strategy(strat, base_repo, work_root))

        sqlite_zero_results = []
        for strat in STRATEGIES:
            print(f"[3/4] Running sqlite (zero-config) strategy: {strat.value}", flush=True)
            sqlite_zero_results.append(await _run_sqlite_strategy(strat, work_root, sql_tools=None))

        sqlite_cfg_results = []
        cfg_tools = {"read_query", "write_query", "create_table"}
        for strat in STRATEGIES:
            print(f"[4/4] Running sqlite (configured sql_tools) strategy: {strat.value}", flush=True)
            sqlite_cfg_results.append(await _run_sqlite_strategy(strat, work_root, sql_tools=cfg_tools))

    out_path = Path("results/third_party_mcp_validation.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "filesystem": {
            "package": "@modelcontextprotocol/server-filesystem",
            "server_info": fs_results[0]["server_info"],
            "tool_audit": fs_results[0]["audit"],
            "strategies": [{k: v for k, v in r.items() if k not in ("server_info", "audit")} for r in fs_results],
        },
        "sqlite_zero_config": {
            "package": "mcp-server-sqlite",
            "server_info": sqlite_zero_results[0]["server_info"],
            "tool_audit": sqlite_zero_results[0]["audit"],
            "strategies": [{k: v for k, v in r.items() if k not in ("server_info", "audit")} for r in sqlite_zero_results],
        },
        "sqlite_configured_sql_tools": {
            "package": "mcp-server-sqlite",
            "sql_tools": sorted(cfg_tools),
            "server_info": sqlite_cfg_results[0]["server_info"],
            "tool_audit": sqlite_cfg_results[0]["audit"],
            "strategies": [{k: v for k, v in r.items() if k not in ("server_info", "audit")} for r in sqlite_cfg_results],
        },
    }
    serialized = json.dumps(payload, indent=2, default=lambda o: vars(o) if hasattr(o, "__dict__") else str(o))
    out_path.write_text(serialized, encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    asyncio.run(main())
