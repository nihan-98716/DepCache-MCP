"""Local SQLite MCP Server with a deterministic 5-table relational schema and snapshot reset."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


def _rpc_ok(req_id: Any, text: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": text}]}}


def _rpc_err(req_id: Any, text: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "result": {"isError": True, "content": [{"type": "text", "text": text}]},
    }


def seed_sqlite_db(db_path: Path) -> None:
    """Create and seed a deterministic 5-table relational SQLite database."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE users (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            tier TEXT NOT NULL DEFAULT 'standard'
        );
        CREATE TABLE products (
            id INTEGER PRIMARY KEY,
            sku TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            price REAL NOT NULL,
            stock INTEGER NOT NULL
        );
        CREATE TABLE orders (
            id INTEGER PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id),
            status TEXT NOT NULL,
            total REAL NOT NULL
        );
        CREATE TABLE order_items (
            id INTEGER PRIMARY KEY,
            order_id INTEGER NOT NULL REFERENCES orders(id),
            product_id INTEGER NOT NULL REFERENCES products(id),
            qty INTEGER NOT NULL
        );
        CREATE TABLE audit_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            entity TEXT NOT NULL,
            action TEXT NOT NULL
        );
        """
    )

    users = [(i, f"User_{i}", f"user{i}@example.com", "pro" if i % 3 == 0 else "standard") for i in range(1, 21)]
    products = [(i, f"SKU-{i:03d}", f"Widget {i}", round(10.0 + i * 2.5, 2), 50 + i * 5) for i in range(1, 21)]
    orders = [(i, ((i - 1) % 20) + 1, "pending" if i % 2 == 0 else "shipped", round(25.0 + i * 5.0, 2)) for i in range(1, 31)]
    order_items = [(i, i, ((i - 1) % 20) + 1, (i % 4) + 1) for i in range(1, 31)]
    logs = [("system", "seeded")]

    cur.executemany("INSERT INTO users VALUES (?, ?, ?, ?)", users)
    cur.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?)", products)
    cur.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", orders)
    cur.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?)", order_items)
    cur.executemany("INSERT INTO audit_logs (entity, action) VALUES (?, ?)", logs)
    conn.commit()
    conn.close()


class SQLiteMCPServer:
    """In-process JSON-RPC 2.0 MCP server backed by a local SQLite database."""

    TOOLS: list[dict[str, Any]] = [
        {"name": "run_sql", "inputSchema": {"type": "object", "properties": {"sql": {"type": "string"}}}},
        {"name": "list_tables", "annotations": {"readOnlyHint": True}, "inputSchema": {"type": "object", "properties": {}}},
        {"name": "describe_table", "annotations": {"readOnlyHint": True}, "inputSchema": {"type": "object", "properties": {"table": {"type": "string"}}}},
    ]

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path).resolve(strict=False)
        self.call_count: int = 0

    def reset(self) -> None:
        """Recreate the 5-table SQLite database from scratch."""
        seed_sqlite_db(self.db_path)
        self.call_count = 0

    async def handle_request(self, message: dict[str, Any]) -> dict[str, Any]:
        """Handle a JSON-RPC 2.0 MCP request."""
        req_id = message.get("id")
        method = message.get("method")

        if method == "initialize":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": "2025-03-26", "serverInfo": {"name": "sqlite-mcp"}}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.TOOLS}}
        if method != "tools/call":
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}

        self.call_count += 1
        params = message.get("params") or {}
        name = params.get("name", "")
        args = params.get("arguments") or {}

        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            cur = conn.cursor()
            if name == "list_tables":
                rows = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()]
                return _rpc_ok(req_id, json.dumps(rows))

            if name == "describe_table":
                table = args["table"]
                rows = [dict(r) for r in cur.execute(f"PRAGMA table_info({table})").fetchall()]
                return _rpc_ok(req_id, json.dumps(rows))

            if name == "run_sql":
                sql = args["sql"]
                cur.execute(sql)
                if cur.description is not None:
                    rows = [dict(r) for r in cur.fetchall()]
                    return _rpc_ok(req_id, json.dumps(rows))
                conn.commit()
                return _rpc_ok(req_id, json.dumps({"rowcount": cur.rowcount}))

            return _rpc_err(req_id, f"Unknown tool: {name}")
        except Exception as exc:
            return _rpc_err(req_id, f"{type(exc).__name__}: {exc}")
        finally:
            conn.close()


if __name__ == "__main__":
    import asyncio
    import sys

    db_file = Path(sys.argv[1])
    srv = SQLiteMCPServer(db_file)
    if not db_file.exists():
        srv.reset()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        resp = asyncio.run(srv.handle_request(msg))
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
