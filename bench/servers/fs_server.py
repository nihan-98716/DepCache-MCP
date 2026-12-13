"""Local Filesystem MCP Server with deterministic snapshot seeding and reset."""

from __future__ import annotations

import json
import re
import shutil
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


def seed_sample_python_repo(root: Path) -> None:
    """Create a realistic 57-file Python repository snapshot for deterministic experiments."""
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)

    (root / "README.md").write_text("# SampleApp\nA modular Python service for MCP caching benchmarks.\n", encoding="utf-8")
    (root / "pyproject.toml").write_text('[project]\nname = "sampleapp"\nversion = "1.0.0"\n', encoding="utf-8")

    # Core source modules
    src_modules = {
        "src/auth.py": "def verify_token(token: str) -> bool:\n    return token.startswith('tok_') and len(token) > 8\n",
        "src/config.py": "DEFAULT_TIMEOUT = 30\nMAX_RETRIES = 3\nDEBUG = False\n",
        "src/db.py": "class Connection:\n    def execute(self, q: str):\n        return {'query': q, 'rows': []}\n",
        "src/pricing.py": "def calc_total(price: float, tax_rate: float = 0.1) -> float:\n    return round(price * (1.0 + tax_rate), 2)\n",
        "src/router.py": "ROUTES = {'/health': 'ok', '/items': 'list_items'}\n",
    }
    for rel, content in src_modules.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    # Additional submodules (30 files across services/, utils/, models/)
    for pkg in ("services", "utils", "models"):
        for i in range(10):
            p = root / "src" / pkg / f"mod_{i}.py"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(
                f'"""Module {pkg}.mod_{i}."""\n\n'
                f"def compute_{i}(x: int) -> int:\n"
                f"    return x * {i + 1}\n",
                encoding="utf-8",
            )

    # Tests (15 files) and docs (5 files)
    for i in range(15):
        p = root / "tests" / f"test_mod_{i}.py"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"def test_case_{i}():\n    assert {i} + 1 == {i + 1}\n", encoding="utf-8")

    for i in range(5):
        p = root / "docs" / f"guide_{i}.md"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"# Guide {i}\nDocumentation section {i}.\n", encoding="utf-8")


class FilesystemMCPServer:
    """In-process JSON-RPC 2.0 MCP server for filesystem operations with snapshot reset."""

    TOOLS: list[dict[str, Any]] = [
        {"name": "read_file", "annotations": {"readOnlyHint": True}, "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}}},
        {"name": "list_dir", "annotations": {"readOnlyHint": True}, "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}}},
        {"name": "grep_search", "annotations": {"readOnlyHint": True}, "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}, "pattern": {"type": "string"}}}},
        {"name": "stat_file", "annotations": {"readOnlyHint": True}, "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}}},
        {"name": "write_file", "annotations": {"destructiveHint": True}, "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}},
        {"name": "append_file", "annotations": {"destructiveHint": True}, "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}},
        {"name": "delete_file", "annotations": {"destructiveHint": True}, "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}}},
        {"name": "rename_file", "annotations": {"destructiveHint": True}, "inputSchema": {"type": "object", "properties": {"src": {"type": "string"}, "dst": {"type": "string"}}}},
        {"name": "rmdir", "annotations": {"destructiveHint": True}, "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}}},
    ]

    def __init__(self, root_dir: str | Path, snapshot_dir: str | Path | None = None) -> None:
        self.root_dir = Path(root_dir).resolve(strict=False)
        self.snapshot_dir = Path(snapshot_dir).resolve(strict=False) if snapshot_dir else None
        self.call_count: int = 0

    def reset(self) -> None:
        """Reset root_dir from snapshot_dir or re-seed the default repository."""
        if self.snapshot_dir is not None and self.snapshot_dir.exists():
            if self.root_dir.exists():
                shutil.rmtree(self.root_dir)
            shutil.copytree(self.snapshot_dir, self.root_dir)
        else:
            seed_sample_python_repo(self.root_dir)
        self.call_count = 0

    def _safe_path(self, raw: str) -> Path:
        p = Path(raw)
        if not p.is_absolute():
            p = self.root_dir / p
        resolved = p.resolve(strict=False)
        if not resolved.is_relative_to(self.root_dir):
            raise ValueError(f"Path escapes workspace root: {raw}")
        return resolved

    async def handle_request(self, message: dict[str, Any]) -> dict[str, Any]:
        """Handle a JSON-RPC 2.0 MCP request."""
        req_id = message.get("id")
        method = message.get("method")

        if method == "initialize":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": "2025-03-26", "serverInfo": {"name": "fs-mcp"}}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.TOOLS}}
        if method != "tools/call":
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}

        self.call_count += 1
        params = message.get("params") or {}
        name = params.get("name", "")
        args = params.get("arguments") or {}

        try:
            if name == "read_file":
                target = self._safe_path(args["path"])
                return _rpc_ok(req_id, target.read_text(encoding="utf-8"))

            if name == "list_dir":
                target = self._safe_path(args.get("path", "."))
                entries = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())
                return _rpc_ok(req_id, json.dumps(entries))

            if name == "grep_search":
                target = self._safe_path(args.get("path", "."))
                pattern = re.compile(args["pattern"])
                matches: list[str] = []
                files = [target] if target.is_file() else sorted(p for p in target.rglob("*") if p.is_file())
                for f in files:
                    rel = f.relative_to(self.root_dir).as_posix()
                    for idx, line in enumerate(f.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
                        if pattern.search(line):
                            matches.append(f"{rel}:{idx}:{line}")
                return _rpc_ok(req_id, "\n".join(matches))

            if name == "stat_file":
                target = self._safe_path(args["path"])
                st = target.stat()
                return _rpc_ok(req_id, json.dumps({"exists": True, "size": st.st_size, "is_dir": target.is_dir()}))

            if name == "write_file":
                target = self._safe_path(args["path"])
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(args["content"], encoding="utf-8")
                return _rpc_ok(req_id, f"wrote {len(args['content'])} bytes")

            if name == "append_file":
                target = self._safe_path(args["path"])
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("a", encoding="utf-8") as fh:
                    fh.write(args["content"])
                return _rpc_ok(req_id, "appended")

            if name == "delete_file":
                target = self._safe_path(args["path"])
                target.unlink()
                return _rpc_ok(req_id, "deleted")

            if name == "rename_file":
                src = self._safe_path(args["src"])
                dst = self._safe_path(args["dst"])
                dst.parent.mkdir(parents=True, exist_ok=True)
                src.rename(dst)
                return _rpc_ok(req_id, "renamed")

            if name == "rmdir":
                target = self._safe_path(args["path"])
                shutil.rmtree(target)
                return _rpc_ok(req_id, "removed_dir")

            return _rpc_err(req_id, f"Unknown tool: {name}")
        except Exception as exc:
            return _rpc_err(req_id, f"{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    import asyncio
    import sys

    root = Path(sys.argv[1])
    srv = FilesystemMCPServer(root)
    if not root.exists():
        srv.reset()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        resp = asyncio.run(srv.handle_request(msg))
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
