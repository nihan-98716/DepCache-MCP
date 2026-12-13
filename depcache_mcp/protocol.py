"""Transparent JSON-RPC 2.0 MCP protocol proxy (in-process, stdio, and HTTP MCP 2025-03-26)."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import json
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from depcache_mcp.cache_engine import CacheEngine

MCP_PROTOCOL_VERSION = "2025-03-26"
UpstreamHandler = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


class MCPProxy:
    """Intercepts MCP JSON-RPC 2.0 messages, classifies tools/list, and caches tools/call."""

    def __init__(self, cache_engine: CacheEngine, server_id: str = "default") -> None:
        self.cache_engine = cache_engine
        self.server_id = server_id

    async def handle_message(
        self,
        message: dict[str, Any],
        upstream_send: UpstreamHandler,
        *,
        task_id: str | None = None,
        turn: int | None = None,
        principal_id: str | None = None,
    ) -> dict[str, Any]:
        """Process a single JSON-RPC 2.0 MCP request and return the response."""
        method = message.get("method")
        req_id = message.get("id")

        # 1. Intercept tools/list to populate the 3-tier startup classifier.
        if method == "tools/list":
            response = await upstream_send(message)
            result = response.get("result")
            if isinstance(result, dict) and isinstance(result.get("tools"), list):
                self.cache_engine.classifier.register_tools(
                    result["tools"], server_id=self.server_id
                )
            return response

        # 2. Intercept tools/call and route through CacheEngine.
        if method == "tools/call":
            params = message.get("params") or {}
            tool_name = str(params.get("name", ""))
            arguments = params.get("arguments") or {}

            async def _invoke_upstream() -> dict[str, Any]:
                return await upstream_send(message)

            cached_or_fresh = await self.cache_engine.execute_call(
                server_id=self.server_id,
                tool_name=tool_name,
                arguments=arguments,
                upstream_fn=_invoke_upstream,
                task_id=task_id,
                turn=turn,
                principal_id=principal_id,
            )
            # Re-bind the JSON-RPC response id to match the incoming request id.
            out = copy.deepcopy(cached_or_fresh)
            if req_id is not None:
                out["id"] = req_id
            return out

        # 3. All other MCP methods (initialize, notifications/*, resources/*, etc.) pass through.
        return await upstream_send(message)


class StdioMCPProxy:
    """Line-delimited JSON-RPC 2.0 stdio proxy with concurrent response-ID dispatching."""

    def __init__(self, proxy: MCPProxy, command: list[str]) -> None:
        self.proxy = proxy
        self.command = command
        self._proc: asyncio.subprocess.Process | None = None
        self._write_lock = asyncio.Lock()
        self._pending: dict[Any, asyncio.Future[dict[str, Any]]] = {}
        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._next_internal_id: int = 1

    async def start(self) -> None:
        """Spawn the upstream MCP server subprocess and start the stdout response dispatcher."""
        self._proc = await asyncio.create_subprocess_exec(
            *self.command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        self._reader_task = asyncio.create_task(self._reader_loop())
        self._stderr_task = asyncio.create_task(self._drain_stderr())

    async def _drain_stderr(self) -> None:
        """Continuously drain subprocess stderr so verbose upstream servers cannot deadlock on a full pipe."""
        assert self._proc is not None
        if self._proc.stderr is None:
            return
        try:
            while True:
                chunk = await self._proc.stderr.read(4096)
                if not chunk:
                    break
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    async def _reader_loop(self) -> None:
        """Continuously read JSON-RPC response lines and dispatch by response id."""
        assert self._proc is not None and self._proc.stdout is not None
        try:
            while True:
                line = await self._proc.stdout.readline()
                if not line:
                    break
                text = line.decode("utf-8").strip()
                if not text:
                    continue
                try:
                    msg = json.loads(text)
                except json.JSONDecodeError:
                    continue
                resp_id = msg.get("id")
                if resp_id is not None:
                    fut = self._pending.pop(resp_id, None)
                    if fut is not None and not fut.done():
                        fut.set_result(msg)
        finally:
            eof_err = EOFError("Upstream MCP server closed stdout unexpectedly.")
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(eof_err)
            self._pending.clear()

    async def send_upstream(self, message: dict[str, Any]) -> dict[str, Any]:
        """Forward a JSON-RPC message over stdio and await its ID-matched response."""
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("StdioMCPProxy has not been started.")

        loop = asyncio.get_running_loop()
        orig_id = message.get("id")
        wire_msg = dict(message)
        if orig_id is None:
            # JSON-RPC notification: send without expecting a response.
            payload = (json.dumps(wire_msg) + "\n").encode("utf-8")
            async with self._write_lock:
                self._proc.stdin.write(payload)
                await self._proc.stdin.drain()
            return {"jsonrpc": "2.0", "result": None}

        # Allocate a unique wire ID so concurrent callers with colliding client IDs cannot race.
        wire_id = f"__depcache_{self._next_internal_id}"
        self._next_internal_id += 1
        wire_msg["id"] = wire_id

        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[wire_id] = fut

        payload = (json.dumps(wire_msg) + "\n").encode("utf-8")
        try:
            async with self._write_lock:
                self._proc.stdin.write(payload)
                await self._proc.stdin.drain()
            resp = await fut
        except Exception:
            self._pending.pop(wire_id, None)
            raise

        out = dict(resp)
        out["id"] = orig_id
        return out

    async def request(
        self, message: dict[str, Any], *, principal_id: str | None = None
    ) -> dict[str, Any]:
        """Send a client JSON-RPC request through the DepCache-MCP proxy layer."""
        return await self.proxy.handle_message(
            message, self.send_upstream, principal_id=principal_id
        )

    async def stop(self) -> None:
        """Terminate the upstream subprocess and stop the reader dispatcher cleanly."""
        if self._proc is not None:
            self._proc.terminate()
            await self._proc.wait()
            self._proc = None
        for attr in ("_reader_task", "_stderr_task"):
            task = getattr(self, attr)
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
                setattr(self, attr, None)


def _parse_sse_jsonrpc(body: str, req_id: Any) -> dict[str, Any]:
    """Extract a JSON-RPC response object from a text/event-stream (SSE) payload."""
    matched: dict[str, Any] | None = None
    last_json: dict[str, Any] | None = None
    data_lines: list[str] = []

    def _flush() -> None:
        nonlocal matched, last_json
        if not data_lines:
            return
        raw = "\n".join(data_lines).strip()
        data_lines.clear()
        if not raw or raw == "[DONE]":
            return
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return
        if isinstance(parsed, dict):
            last_json = parsed
            if req_id is not None and parsed.get("id") == req_id:
                matched = parsed

    for line in body.splitlines():
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
        elif line.strip() == "":
            _flush()
    _flush()

    if matched is not None:
        return matched
    if req_id is not None:
        raise ValueError(f"SSE response contained no JSON-RPC payload matching id={req_id!r}.")
    if last_json is not None:
        return last_json
    raise ValueError("SSE response contained no valid JSON-RPC payload.")


class HTTPMCPProxy:
    """HTTP JSON-RPC 2.0 proxy targeting MCP 2025-03-26 Streamable-HTTP (JSON and SSE responses)."""

    def __init__(
        self,
        proxy: MCPProxy,
        upstream_url: str,
        timeout: float = 30.0,
        *,
        protocol_version: str = MCP_PROTOCOL_VERSION,
        session_id: str | None = None,
    ) -> None:
        self.proxy = proxy
        self.upstream_url = upstream_url
        self.protocol_version = protocol_version
        self.session_id = session_id
        self._client = httpx.AsyncClient(timeout=timeout)

    async def send_upstream(self, message: dict[str, Any]) -> dict[str, Any]:
        """POST a JSON-RPC message to the upstream MCP HTTP server (handles JSON and SSE)."""
        headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
            "MCP-Protocol-Version": self.protocol_version,
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id

        resp = await self._client.post(self.upstream_url, json=message, headers=headers)
        resp.raise_for_status()

        if "mcp-session-id" in resp.headers:
            self.session_id = resp.headers["mcp-session-id"]

        req_id = message.get("id")
        content_type = resp.headers.get("content-type", "").lower()
        if "text/event-stream" in content_type:
            return _parse_sse_jsonrpc(resp.text, req_id)
        if resp.status_code == 202 or not resp.content:
            if req_id is not None:
                raise ValueError(
                    f"Upstream HTTP server returned status {resp.status_code} with empty body "
                    f"for JSON-RPC request id={req_id!r}."
                )
            return {"jsonrpc": "2.0", "id": None, "result": None}
        parsed = resp.json()
        if not isinstance(parsed, dict):
            raise ValueError("Upstream HTTP JSON-RPC response must be a JSON object.")
        if req_id is not None and parsed.get("id") != req_id:
            raise ValueError(
                f"Upstream HTTP JSON-RPC response id={parsed.get('id')!r} "
                f"does not match request id={req_id!r}."
            )
        return parsed

    async def request(
        self, message: dict[str, Any], *, principal_id: str | None = None
    ) -> dict[str, Any]:
        """Route an HTTP MCP JSON-RPC request through the DepCache-MCP proxy."""
        return await self.proxy.handle_message(
            message, self.send_upstream, principal_id=principal_id
        )

    async def close(self) -> None:
        """Close the underlying async HTTP client."""
        await self._client.aclose()
