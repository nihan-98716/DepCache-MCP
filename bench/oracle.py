"""Shadow-Oracle stale-read verifier and structured JSONL benchmark logger."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from depcache_mcp.protocol import MCPProxy, UpstreamHandler


@dataclass(slots=True)
class OracleRecord:
    """Single benchmark tool-call telemetry record including ground-truth staleness flag."""

    task_id: str
    strategy: str
    server_id: str
    turn: int
    tool: str
    cache_status: str
    stale_flag: bool
    upstream_ms: float
    proxy_ms: float
    total_ms: float
    tokens_est: int


def _extract_payload_signature(response: dict[str, Any]) -> str:
    """Normalize MCP response result payload for exact stale-read comparison."""
    result = response.get("result")
    return json.dumps(result, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class ShadowOracleHarness:
    """Wraps MCPProxy and checks every cache HIT against an untimed fresh upstream read."""

    def __init__(
        self,
        proxy: MCPProxy,
        upstream_send: UpstreamHandler,
        oracle_send: UpstreamHandler | None = None,
        log_path: str | Path | None = None,
    ) -> None:
        self.proxy = proxy
        self.upstream_send = upstream_send
        # Optional separate zero-latency oracle handler (e.g., skip_latency=True on REST server)
        self.oracle_send = oracle_send or upstream_send
        self.log_path = Path(log_path) if log_path is not None else None
        self.records: list[OracleRecord] = []

    async def initialize_and_list_tools(self) -> None:
        """Perform MCP initialize + tools/list handshake through the proxy."""
        await self.proxy.handle_message({"jsonrpc": "2.0", "id": 0, "method": "initialize"}, self.upstream_send)
        await self.proxy.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, self.upstream_send)

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        task_id: str = "default",
        turn: int = 1,
        req_id: int | None = None,
    ) -> dict[str, Any]:
        """Execute a tool call via MCPProxy, verify any HIT against the shadow oracle, and log JSONL."""
        msg = {
            "jsonrpc": "2.0",
            "id": req_id if req_id is not None else turn + 10,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
        }
        t0 = time.perf_counter()
        response = await self.proxy.handle_message(msg, self.upstream_send, task_id=task_id, turn=turn)
        total_ms = (time.perf_counter() - t0) * 1000.0

        ev = self.proxy.cache_engine.last_event
        cache_status = ev.cache_status if ev is not None else "UNKNOWN"
        upstream_ms = ev.upstream_ms if ev is not None else 0.0
        proxy_ms = ev.proxy_ms if ev is not None else 0.0

        stale_flag = False
        if cache_status == "HIT":
            fresh = await self.oracle_send(msg)
            stale_flag = _extract_payload_signature(response) != _extract_payload_signature(fresh)

        payload_text = _extract_payload_signature(response)
        tokens_est = max(1, len(payload_text) // 4)

        rec = OracleRecord(
            task_id=task_id,
            strategy=self.proxy.cache_engine.strategy.value,
            server_id=self.proxy.server_id,
            turn=turn,
            tool=tool_name,
            cache_status=cache_status,
            stale_flag=stale_flag,
            upstream_ms=round(upstream_ms, 4),
            proxy_ms=round(proxy_ms, 4),
            total_ms=round(total_ms, 4),
            tokens_est=tokens_est,
        )
        self.records.append(rec)
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(rec)) + "\n")

        return response

    def summary(self) -> dict[str, Any]:
        """Compute aggregate stale-read rate, hit rate, admission, and latency metrics."""
        reads = [
            r
            for r in self.records
            if r.cache_status in ("HIT", "MISS", "STALE_ABORT", "ERROR_SKIP", "BYPASS", "ADMIT_SKIP")
        ]
        hits = [r for r in self.records if r.cache_status == "HIT"]
        admit_skips = [r for r in self.records if r.cache_status == "ADMIT_SKIP"]
        stale_hits = [r for r in hits if r.stale_flag]
        total_reads = len(reads)
        hit_rate = (len(hits) / total_reads) if total_reads else 0.0
        stale_rate_over_reads = (len(stale_hits) / total_reads) if total_reads else 0.0
        stale_rate_over_hits = (len(stale_hits) / len(hits)) if hits else 0.0
        total_latency_ms = sum(r.total_ms for r in self.records)
        ce = self.proxy.cache_engine
        return {
            "total_calls": len(self.records),
            "total_reads": total_reads,
            "hits": len(hits),
            "admit_skips": len(admit_skips),
            "admissions": ce.admissions,
            "evictions": ce.total_evictions,
            "stale_reads": len(stale_hits),
            "hit_rate": round(hit_rate, 4),
            "stale_read_rate": round(stale_rate_over_reads, 4),
            "stale_hit_rate": round(stale_rate_over_hits, 4),
            "total_latency_ms": round(total_latency_ms, 3),
        }
