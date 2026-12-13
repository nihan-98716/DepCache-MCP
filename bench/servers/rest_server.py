"""Latency-injected local REST Issue-Tracker MCP server (SQLite-backed with deterministic jitter)."""

from __future__ import annotations

import asyncio
import json
import random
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


def seed_issues_db(db_path: Path) -> None:
    """Create and seed a deterministic 25-issue tracker database."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE issues (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            body TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'open',
            priority TEXT NOT NULL DEFAULT 'medium'
        )
        """
    )
    rows = [
        (
            f"Issue #{i}: Component {i % 5} bug",
            f"Detailed reproduction steps for issue {i}.",
            "open" if i % 3 != 0 else "closed",
            "high" if i % 4 == 0 else "medium",
        )
        for i in range(1, 26)
    ]
    cur.executemany("INSERT INTO issues (title, body, status, priority) VALUES (?, ?, ?, ?)", rows)
    conn.commit()
    conn.close()


class RESTIssueTrackerMCPServer:
    """Local REST Issue-Tracker MCP server with configurable simulated network latency."""

    TOOLS: list[dict[str, Any]] = [
        {"name": "list_issues", "annotations": {"readOnlyHint": True}, "inputSchema": {"type": "object", "properties": {"status": {"type": "string"}}}},
        {"name": "get_issue", "annotations": {"readOnlyHint": True}, "inputSchema": {"type": "object", "properties": {"issue_id": {"type": "integer"}}}},
        {"name": "search_issues", "annotations": {"readOnlyHint": True}, "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}}},
        {"name": "create_issue", "annotations": {"destructiveHint": True}, "inputSchema": {"type": "object", "properties": {"title": {"type": "string"}, "body": {"type": "string"}, "status": {"type": "string"}}}},
        {"name": "update_issue", "annotations": {"destructiveHint": True}, "inputSchema": {"type": "object", "properties": {"issue_id": {"type": "integer"}, "status": {"type": "string"}, "title": {"type": "string"}}}},
        {"name": "delete_issue", "annotations": {"destructiveHint": True}, "inputSchema": {"type": "object", "properties": {"issue_id": {"type": "integer"}}}},
    ]

    def __init__(
        self,
        db_path: str | Path,
        *,
        min_latency_ms: float = 150.0,
        max_latency_ms: float = 350.0,
        seed: int = 42,
    ) -> None:
        self.db_path = Path(db_path).resolve(strict=False)
        self.min_latency_ms = min_latency_ms
        self.max_latency_ms = max_latency_ms
        self._seed = seed
        self._rng = random.Random(seed)
        self.call_count: int = 0

    def reset(self) -> None:
        """Reset issue database and deterministic latency RNG."""
        seed_issues_db(self.db_path)
        self._rng = random.Random(self._seed)
        self.call_count = 0

    async def handle_request(self, message: dict[str, Any], *, skip_latency: bool = False) -> dict[str, Any]:
        """Handle a JSON-RPC 2.0 MCP request with optional simulated network latency."""
        req_id = message.get("id")
        method = message.get("method")

        if method == "initialize":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": "2025-03-26", "serverInfo": {"name": "rest-mcp"}}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.TOOLS}}
        if method != "tools/call":
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}

        if not skip_latency and self.max_latency_ms > 0:
            delay_s = self._rng.uniform(self.min_latency_ms, self.max_latency_ms) / 1000.0
            await asyncio.sleep(delay_s)

        self.call_count += 1
        params = message.get("params") or {}
        name = params.get("name", "")
        args = params.get("arguments") or {}

        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            cur = conn.cursor()
            if name == "list_issues":
                status = args.get("status")
                if status:
                    rows = [dict(r) for r in cur.execute("SELECT * FROM issues WHERE status = ? ORDER BY id", (status,)).fetchall()]
                else:
                    rows = [dict(r) for r in cur.execute("SELECT * FROM issues ORDER BY id").fetchall()]
                return _rpc_ok(req_id, json.dumps(rows))

            if name == "get_issue":
                row = cur.execute("SELECT * FROM issues WHERE id = ?", (int(args["issue_id"]),)).fetchone()
                if row is None:
                    return _rpc_err(req_id, f"Issue {args['issue_id']} not found")
                return _rpc_ok(req_id, json.dumps(dict(row)))

            if name == "search_issues":
                q = f"%{args['query']}%"
                rows = [
                    dict(r)
                    for r in cur.execute(
                        "SELECT * FROM issues WHERE title LIKE ? OR body LIKE ? ORDER BY id",
                        (q, q),
                    ).fetchall()
                ]
                return _rpc_ok(req_id, json.dumps(rows))

            if name == "create_issue":
                cur.execute(
                    "INSERT INTO issues (title, body, status, priority) VALUES (?, ?, ?, ?)",
                    (args["title"], args.get("body", ""), args.get("status", "open"), args.get("priority", "medium")),
                )
                conn.commit()
                return _rpc_ok(req_id, json.dumps({"id": cur.lastrowid, "created": True}))

            if name == "update_issue":
                issue_id = int(args["issue_id"])
                updates = []
                vals: list[Any] = []
                for field in ("status", "title", "body", "priority"):
                    if field in args and args[field] is not None:
                        updates.append(f"{field} = ?")
                        vals.append(args[field])
                if not updates:
                    return _rpc_err(req_id, "No fields to update")
                vals.append(issue_id)
                cur.execute(f"UPDATE issues SET {', '.join(updates)} WHERE id = ?", vals)
                conn.commit()
                return _rpc_ok(req_id, json.dumps({"id": issue_id, "updated": cur.rowcount > 0}))

            if name == "delete_issue":
                issue_id = int(args["issue_id"])
                cur.execute("DELETE FROM issues WHERE id = ?", (issue_id,))
                conn.commit()
                return _rpc_ok(req_id, json.dumps({"id": issue_id, "deleted": cur.rowcount > 0}))

            return _rpc_err(req_id, f"Unknown tool: {name}")
        except Exception as exc:
            return _rpc_err(req_id, f"{type(exc).__name__}: {exc}")
        finally:
            conn.close()
