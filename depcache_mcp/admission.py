"""Online self-calibrating latency- and churn-aware adaptive admission controller for DepCache-MCP."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class AdmissionConfig:
    """Configuration for online latency- and churn-aware cache admission.

    The latency gate uses a self-calibrating break-even rule:
        ema_upstream_ms >= max(latency_threshold_ms, overhead_multiplier * ema_proxy_ms)
    so tools whose upstream execution time is comparable to the proxy's own
    parsing/indexing overhead (e.g., local SQLite with sqlglot AST parsing) are
    automatically bypassed, while slower local/networked tools are cached.
    """

    overhead_multiplier: float = 2.0
    latency_threshold_ms: float = 0.0
    ema_alpha: float = 0.3
    latency_warmup_calls: int = 2
    churn_threshold: float = 0.45
    churn_decay: float = 0.95
    min_uri_observations: int = 4


class AdaptiveAdmissionController:
    """Online controller deciding whether a read result justifies cache admission."""

    def __init__(self, config: AdmissionConfig | None = None) -> None:
        self.config = config or AdmissionConfig()
        self._tool_ema_ms: dict[tuple[str, str], float] = {}
        self._tool_proxy_ema_ms: dict[tuple[str, str], float] = {}
        self._tool_obs: dict[tuple[str, str], int] = {}
        self._uri_reads: dict[str, float] = {}
        self._uri_writes: dict[str, float] = {}
        self._uri_obs: dict[str, int] = {}

        # Telemetry counters
        self.latency_bypasses: int = 0
        self.latency_rejects: int = 0
        self.churn_rejects: int = 0
        self.admitted: int = 0

    def effective_latency_threshold_ms(self, server_id: str, tool_name: str) -> float:
        """Compute self-calibrating break-even latency threshold for (server_id, tool_name)."""
        proxy_ema = self._tool_proxy_ema_ms.get((server_id, tool_name), 0.0)
        dynamic_thresh = self.config.overhead_multiplier * proxy_ema if self.config.overhead_multiplier > 0.0 else 0.0
        return max(self.config.latency_threshold_ms, dynamic_thresh)

    def should_fast_bypass(self, server_id: str, tool_name: str) -> bool:
        """Return True if a tool is warmed up and faster than its effective break-even threshold."""
        thresh = self.effective_latency_threshold_ms(server_id, tool_name)
        if thresh <= 0.0:
            return False
        key = (server_id, tool_name)
        if self._tool_obs.get(key, 0) < self.config.latency_warmup_calls:
            return False
        ema = self._tool_ema_ms.get(key)
        return ema is not None and ema < thresh

    def all_server_tools_fast_bypassed(self, server_id: str) -> bool:
        """Return True if at least one tool on server_id is tracked and all are currently fast-bypassed."""
        keys = [k for k in self._tool_obs if k[0] == server_id]
        return bool(keys) and all(self.should_fast_bypass(s, t) for s, t in keys)

    def observe_read_latency(
        self,
        server_id: str,
        tool_name: str,
        upstream_ms: float,
        proxy_ms: float | None = None,
    ) -> float:
        """Update per-tool EMA upstream latency (and optional proxy overhead EMA) and return new upstream EMA."""
        key = (server_id, tool_name)
        alpha = self.config.ema_alpha
        prev = self._tool_ema_ms.get(key)
        ema = float(upstream_ms) if prev is None else (alpha * float(upstream_ms) + (1.0 - alpha) * prev)
        self._tool_ema_ms[key] = ema
        self._tool_obs[key] = self._tool_obs.get(key, 0) + 1

        if proxy_ms is not None:
            prev_p = self._tool_proxy_ema_ms.get(key)
            self._tool_proxy_ema_ms[key] = (
                float(proxy_ms) if prev_p is None else (alpha * float(proxy_ms) + (1.0 - alpha) * prev_p)
            )
        return ema

    def observe_read_uris(self, uris: set[str]) -> None:
        """Record a read observation across touched exact Resource URIs with exponential decay."""
        decay = self.config.churn_decay
        for u in uris:
            self._uri_reads[u] = self._uri_reads.get(u, 0.0) * decay + 1.0
            self._uri_writes[u] = self._uri_writes.get(u, 0.0) * decay
            self._uri_obs[u] = self._uri_obs.get(u, 0) + 1

    def observe_write_uris(self, uris: set[str]) -> None:
        """Record a mutation observation across touched exact Resource URIs with exponential decay."""
        decay = self.config.churn_decay
        for u in uris:
            self._uri_writes[u] = self._uri_writes.get(u, 0.0) * decay + 1.0
            self._uri_reads[u] = self._uri_reads.get(u, 0.0) * decay
            self._uri_obs[u] = self._uri_obs.get(u, 0) + 1

    def tool_ema_ms(self, server_id: str, tool_name: str) -> float | None:
        """Return the current EMA upstream latency for a tool, or None if unseen."""
        return self._tool_ema_ms.get((server_id, tool_name))

    def tool_proxy_ema_ms(self, server_id: str, tool_name: str) -> float | None:
        """Return the current EMA proxy overhead for a tool, or None if unseen."""
        return self._tool_proxy_ema_ms.get((server_id, tool_name))

    def uri_read_ratio(self, uri: str) -> float:
        """Return decayed read-stability ratio R / (R + W) for a URI (1.0 if unseen)."""
        r = self._uri_reads.get(uri, 0.0)
        w = self._uri_writes.get(uri, 0.0)
        total = r + w
        return (r / total) if total > 0.0 else 1.0

    def should_admit(self, server_id: str, tool_name: str, exact_uris: set[str]) -> tuple[bool, str]:
        """Decide whether to admit a freshly fetched read response into the cache."""
        thresh = self.effective_latency_threshold_ms(server_id, tool_name)
        if thresh > 0.0:
            ema = self._tool_ema_ms.get((server_id, tool_name))
            if ema is not None and ema < thresh:
                self.latency_rejects += 1
                return False, "latency"

        if self.config.churn_threshold > 0.0:
            for u in exact_uris:
                if self._uri_obs.get(u, 0) >= self.config.min_uri_observations:
                    if self.uri_read_ratio(u) < self.config.churn_threshold:
                        self.churn_rejects += 1
                        return False, "churn"

        self.admitted += 1
        return True, "admit"

    def clear(self) -> None:
        """Reset all learned latency and churn statistics."""
        self._tool_ema_ms.clear()
        self._tool_proxy_ema_ms.clear()
        self._tool_obs.clear()
        self._uri_reads.clear()
        self._uri_writes.clear()
        self._uri_obs.clear()
        self.latency_bypasses = 0
        self.latency_rejects = 0
        self.churn_rejects = 0
        self.admitted = 0

    def stats(self) -> dict[str, Any]:
        """Return diagnostic admission controller statistics."""
        return {
            "tracked_tools": len(self._tool_ema_ms),
            "tracked_uris": len(self._uri_obs),
            "admitted": self.admitted,
            "latency_bypasses": self.latency_bypasses,
            "latency_rejects": self.latency_rejects,
            "churn_rejects": self.churn_rejects,
        }
