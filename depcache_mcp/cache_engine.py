"""Coherence cache engine with canonical key hashing, LRU eviction, epoch concurrency guard, and 5 strategies."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import time
from collections import OrderedDict, defaultdict
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from depcache_mcp.admission import AdaptiveAdmissionController, AdmissionConfig
from depcache_mcp.classifier import ToolClass, ToolClassifier
from depcache_mcp.dep_graph import DependencyGraph
from depcache_mcp.uri_extractor import ResourceURIExtractor, URIExtractionResult


class CacheStrategy(str, Enum):
    """Supported caching strategies for comparative benchmarking."""

    NO_CACHE = "no_cache"
    NAIVE_TTL = "naive_ttl"
    FLUSH_ALL = "flush_all"
    DEPCACHE = "depcache"
    DEPCACHE_ADAPTIVE = "depcache_adaptive"


@dataclass(slots=True)
class CacheEntry:
    """Stored response payload with admission timestamp (dependency edges live in DependencyGraph)."""

    key: str
    response: dict[str, Any]
    stored_at: float


@dataclass(slots=True)
class TelemetryEvent:
    """Structured per-call telemetry record for JSONL benchmark logging."""

    timestamp: float
    server_id: str
    tool_name: str
    tool_class: str
    strategy: str
    cache_status: str  # HIT, MISS, BYPASS, MUTATE, STALE_ABORT, ERROR_SKIP, ADMIT_SKIP
    upstream_ms: float
    proxy_ms: float
    evicted_count: int
    cache_size: int
    task_id: str | None = None
    turn: int | None = None


def canonical_cache_key(
    server_id: str,
    tool_name: str,
    arguments: dict[str, Any] | None,
    *,
    principal_id: str | None = None,
) -> str:
    """Compute SHA-256 canonical cache key scoped by principal, server, tool, and sorted JSON args."""
    args_str = json.dumps(arguments or {}, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    scope = principal_id if principal_id is not None else "default"
    payload = f"{scope}||{server_id}||{tool_name}||{args_str}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def is_error_response(response: dict[str, Any]) -> bool:
    """Return True if a JSON-RPC or MCP tool response represents an error."""
    if not isinstance(response, dict):
        return True
    if "error" in response and response["error"] is not None:
        return True
    result = response.get("result")
    if isinstance(result, dict) and result.get("isError") is True:
        return True
    return False


def _mutation_epoch_targets(extraction: URIExtractionResult) -> set[str]:
    """Return all epoch keys that must be bumped when a mutation occurs."""
    targets: set[str] = set()
    for u in extraction.exact_uris:
        targets.add(u)
        dir_u = u if u.endswith("/") else f"{u}/"
        targets.add(dir_u)
        targets.add(f"subtree:{dir_u}")
    for anc in extraction.ancestor_uris:
        anc_dir = anc if anc.endswith("/") else f"{anc}/"
        targets.add(anc_dir)
        targets.add(f"subtree:{anc_dir}")
    return targets


class CacheEngine:
    """Coherence-preserving MCP tool-call cache engine with pluggable baseline strategies."""

    def __init__(
        self,
        strategy: CacheStrategy = CacheStrategy.DEPCACHE,
        max_entries: int = 10_000,
        ttl_seconds: float = 30.0,
        classifier: ToolClassifier | None = None,
        uri_extractor: ResourceURIExtractor | None = None,
        admission_controller: AdaptiveAdmissionController | None = None,
        admission_config: AdmissionConfig | None = None,
        telemetry_path: str | Path | None = None,
        retain_events: bool = True,
    ) -> None:
        self.strategy = strategy
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self.classifier = classifier or ToolClassifier()
        self.uri_extractor = uri_extractor or ResourceURIExtractor()
        self.dep_graph = DependencyGraph()
        self.admission = admission_controller or AdaptiveAdmissionController(admission_config)

        self._store: OrderedDict[str, CacheEntry] = OrderedDict()
        self._epochs: dict[str, int] = defaultdict(int)
        self._global_epoch: int = 0
        self._any_mutation_epoch: int = 0
        self._lock = asyncio.Lock()

        self._telemetry_path = Path(telemetry_path) if telemetry_path is not None else None
        self.retain_events = retain_events
        self.events: list[TelemetryEvent] = []
        self.last_event: TelemetryEvent | None = None

        # Running summary counters
        self.hits: int = 0
        self.misses: int = 0
        self.bypasses: int = 0
        self.admissions: int = 0
        self.admit_skips: int = 0
        self.mutations: int = 0
        self.stale_aborts: int = 0
        self.error_skips: int = 0
        self.total_evictions: int = 0

    def _snapshot_epochs(
        self, extraction: URIExtractionResult
    ) -> tuple[int, int | None, dict[str, int]]:
        watch_uris = extraction.exact_uris | extraction.subtree_uris
        is_unscoped = extraction.is_global or not watch_uris
        any_mut = self._any_mutation_epoch if is_unscoped else None
        return self._global_epoch, any_mut, {u: self._epochs[u] for u in watch_uris}

    def _epochs_match(self, snapshot: tuple[int, int | None, dict[str, int]]) -> bool:
        g_epoch, any_mut_epoch, uri_epochs = snapshot
        if self._global_epoch != g_epoch:
            return False
        if any_mut_epoch is not None and self._any_mutation_epoch != any_mut_epoch:
            return False
        for uri, expected in uri_epochs.items():
            if self._epochs[uri] != expected:
                return False
        return True

    def _bump_epochs(self, extraction: URIExtractionResult, force_global: bool = False) -> None:
        self._any_mutation_epoch += 1
        if force_global or extraction.is_global or extraction.is_directory_op:
            self._global_epoch += 1
        for target in _mutation_epoch_targets(extraction):
            self._epochs[target] += 1

    def _evict_lru_if_needed(self) -> int:
        evicted = 0
        while len(self._store) > self.max_entries:
            oldest_key, _ = self._store.popitem(last=False)
            self.dep_graph.unregister(oldest_key)
            evicted += 1
        return evicted

    def _record_event(self, event: TelemetryEvent) -> None:
        self.last_event = event
        if self.retain_events:
            self.events.append(event)
        if self._telemetry_path is not None:
            self._telemetry_path.parent.mkdir(parents=True, exist_ok=True)
            with self._telemetry_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(event)) + "\n")

    def _is_depcache_family(self) -> bool:
        return self.strategy in (CacheStrategy.DEPCACHE, CacheStrategy.DEPCACHE_ADAPTIVE)

    async def execute_call(
        self,
        server_id: str,
        tool_name: str,
        arguments: dict[str, Any] | None,
        upstream_fn: Callable[[], Awaitable[dict[str, Any]]],
        *,
        task_id: str | None = None,
        turn: int | None = None,
        principal_id: str | None = None,
    ) -> dict[str, Any]:
        """Execute a tool call through the configured caching strategy with full telemetry."""
        t_start = time.perf_counter()

        # 1a. NO_CACHE: instrumented pass-through baseline (no classification or URI extraction).
        if self.strategy == CacheStrategy.NO_CACHE:
            t_up_start = time.perf_counter()
            response = await upstream_fn()
            t_up_end = time.perf_counter()
            upstream_ms = (t_up_end - t_up_start) * 1000.0
            proxy_ms = max(0.0, (t_up_end - t_start) * 1000.0 - upstream_ms)
            self.bypasses += 1
            self._record_event(
                TelemetryEvent(
                    timestamp=time.time(),
                    server_id=server_id,
                    tool_name=tool_name,
                    tool_class="BYPASS",
                    strategy=self.strategy.value,
                    cache_status="BYPASS",
                    upstream_ms=upstream_ms,
                    proxy_ms=proxy_ms,
                    evicted_count=0,
                    cache_size=len(self._store),
                    task_id=task_id,
                    turn=turn,
                )
            )
            return response

        tool_class = self.classifier.classify_call(tool_name, arguments, server_id=server_id)

        # 1b. VOLATILE: always bypass directly to upstream.
        if tool_class == ToolClass.VOLATILE:
            t_up_start = time.perf_counter()
            response = await upstream_fn()
            t_up_end = time.perf_counter()
            upstream_ms = (t_up_end - t_up_start) * 1000.0
            proxy_ms = max(0.0, (t_up_end - t_start) * 1000.0 - upstream_ms)
            self.bypasses += 1
            self._record_event(
                TelemetryEvent(
                    timestamp=time.time(),
                    server_id=server_id,
                    tool_name=tool_name,
                    tool_class=tool_class.value,
                    strategy=self.strategy.value,
                    cache_status="BYPASS",
                    upstream_ms=upstream_ms,
                    proxy_ms=proxy_ms,
                    evicted_count=0,
                    cache_size=len(self._store),
                    task_id=task_id,
                    turn=turn,
                )
            )
            return response

        # 1c. DEPCACHE_ADAPTIVE fast-path latency bypass for warmed-up sub-threshold READ tools.
        # Safe for coherence because bypassed READs never write into the cache.
        if (
            self.strategy == CacheStrategy.DEPCACHE_ADAPTIVE
            and tool_class == ToolClass.READ
            and self.admission.should_fast_bypass(server_id, tool_name)
        ):
            t_up_start = time.perf_counter()
            response = await upstream_fn()
            t_up_end = time.perf_counter()
            upstream_ms = (t_up_end - t_up_start) * 1000.0
            if not is_error_response(response):
                self.admission.observe_read_latency(server_id, tool_name, upstream_ms)
            self.admission.latency_bypasses += 1
            self.admit_skips += 1
            self.misses += 1
            proxy_ms = max(0.0, (time.perf_counter() - t_start) * 1000.0 - upstream_ms)
            self._record_event(
                TelemetryEvent(
                    timestamp=time.time(),
                    server_id=server_id,
                    tool_name=tool_name,
                    tool_class=tool_class.value,
                    strategy=self.strategy.value,
                    cache_status="ADMIT_SKIP",
                    upstream_ms=upstream_ms,
                    proxy_ms=proxy_ms,
                    evicted_count=0,
                    cache_size=len(self._store),
                    task_id=task_id,
                    turn=turn,
                )
            )
            return response

        extraction = self.uri_extractor.extract(tool_name, arguments, server_id=server_id)
        if tool_class == ToolClass.MUTATE_GLOBAL:
            extraction.is_global = True

        # 2. MUTATE / MUTATE_GLOBAL path — ALWAYS executes locked before-and-after epoch bumps.
        if tool_class in (ToolClass.MUTATE, ToolClass.MUTATE_GLOBAL):
            if self._is_depcache_family() or self.strategy == CacheStrategy.FLUSH_ALL:
                async with self._lock:
                    self._bump_epochs(
                        extraction,
                        force_global=(self.strategy == CacheStrategy.FLUSH_ALL),
                    )

            t_up_start = time.perf_counter()
            evicted_count = 0
            try:
                response = await upstream_fn()
            finally:
                t_up_end = time.perf_counter()
                upstream_ms = (t_up_end - t_up_start) * 1000.0
                # Conservatively bump epochs and invalidate after EVERY attempted mutation,
                # including error responses and raised exceptions (partial side effects possible).
                async with self._lock:
                    if self.strategy == CacheStrategy.DEPCACHE_ADAPTIVE:
                        self.admission.observe_write_uris(extraction.exact_uris)
                    if self.strategy == CacheStrategy.FLUSH_ALL:
                        evicted_count = len(self._store)
                        self._store.clear()
                        self.dep_graph.clear()
                        self._global_epoch += 1
                        self._any_mutation_epoch += 1
                    elif self._is_depcache_family():
                        self._bump_epochs(extraction, force_global=False)
                        evicted_keys = self.dep_graph.invalidate_for_mutation(extraction)
                        for k in evicted_keys:
                            if self._store.pop(k, None) is not None:
                                evicted_count += 1

            self.mutations += 1
            self.total_evictions += evicted_count
            proxy_ms = max(0.0, (time.perf_counter() - t_start) * 1000.0 - upstream_ms)
            self._record_event(
                TelemetryEvent(
                    timestamp=time.time(),
                    server_id=server_id,
                    tool_name=tool_name,
                    tool_class=tool_class.value,
                    strategy=self.strategy.value,
                    cache_status="MUTATE",
                    upstream_ms=upstream_ms,
                    proxy_ms=proxy_ms,
                    evicted_count=evicted_count,
                    cache_size=len(self._store),
                    task_id=task_id,
                    turn=turn,
                )
            )
            return response

        # 3. READ path
        key = self._compute_read_key(
            server_id, tool_name, arguments, extraction, principal_id=principal_id
        )

        async with self._lock:
            entry = self._store.get(key)
            if entry is not None:
                if self.strategy == CacheStrategy.NAIVE_TTL and (
                    time.monotonic() - entry.stored_at > self.ttl_seconds
                ):
                    self._store.pop(key, None)
                    self.dep_graph.unregister(key)
                    entry = None
                else:
                    self._store.move_to_end(key)
                    cached_copy = copy.deepcopy(entry.response)
                    if self.strategy == CacheStrategy.DEPCACHE_ADAPTIVE:
                        self.admission.observe_read_uris(extraction.exact_uris)
                    self.hits += 1
                    proxy_ms = (time.perf_counter() - t_start) * 1000.0
                    self._record_event(
                        TelemetryEvent(
                            timestamp=time.time(),
                            server_id=server_id,
                            tool_name=tool_name,
                            tool_class=tool_class.value,
                            strategy=self.strategy.value,
                            cache_status="HIT",
                            upstream_ms=0.0,
                            proxy_ms=proxy_ms,
                            evicted_count=0,
                            cache_size=len(self._store),
                            task_id=task_id,
                            turn=turn,
                        )
                    )
                    return cached_copy

            epoch_snapshot = self._snapshot_epochs(extraction)

        t_up_start = time.perf_counter()
        response = await upstream_fn()
        t_up_end = time.perf_counter()
        upstream_ms = (t_up_end - t_up_start) * 1000.0

        evicted_count = 0
        if is_error_response(response):
            cache_status = "ERROR_SKIP"
            self.error_skips += 1
            self.misses += 1
        else:
            async with self._lock:
                if self.strategy == CacheStrategy.DEPCACHE_ADAPTIVE:
                    est_proxy_ms = max(0.0, (time.perf_counter() - t_start) * 1000.0 - upstream_ms)
                    self.admission.observe_read_latency(
                        server_id, tool_name, upstream_ms, proxy_ms=est_proxy_ms
                    )
                    self.admission.observe_read_uris(extraction.exact_uris)

                if (
                    self._is_depcache_family() or self.strategy == CacheStrategy.FLUSH_ALL
                ) and not self._epochs_match(epoch_snapshot):
                    cache_status = "STALE_ABORT"
                    self.stale_aborts += 1
                    self.misses += 1
                else:
                    admit = True
                    if self.strategy == CacheStrategy.DEPCACHE_ADAPTIVE:
                        admit, _ = self.admission.should_admit(
                            server_id, tool_name, extraction.exact_uris
                        )

                    if not admit:
                        cache_status = "ADMIT_SKIP"
                        self.admit_skips += 1
                        self.misses += 1
                    else:
                        self._store[key] = CacheEntry(
                            key=key,
                            response=copy.deepcopy(response),
                            stored_at=time.monotonic(),
                        )
                        self._store.move_to_end(key)
                        if self._is_depcache_family():
                            self.dep_graph.register(key, extraction)
                        evicted_count = self._evict_lru_if_needed()
                        self.total_evictions += evicted_count
                        self.admissions += 1
                        cache_status = "MISS"
                        self.misses += 1

        proxy_ms = max(0.0, (time.perf_counter() - t_start) * 1000.0 - upstream_ms)
        self._record_event(
            TelemetryEvent(
                timestamp=time.time(),
                server_id=server_id,
                tool_name=tool_name,
                tool_class=tool_class.value,
                strategy=self.strategy.value,
                cache_status=cache_status,
                upstream_ms=upstream_ms,
                proxy_ms=proxy_ms,
                evicted_count=evicted_count,
                cache_size=len(self._store),
                task_id=task_id,
                turn=turn,
            )
        )
        return response

    def _compute_read_key(
        self,
        server_id: str,
        tool_name: str,
        arguments: dict[str, Any] | None,
        extraction: URIExtractionResult,
        *,
        principal_id: str | None = None,
    ) -> str:
        """Compute canonical cache key incorporating normalized Resource URIs to defeat aliasing."""
        if not arguments:
            return canonical_cache_key(server_id, tool_name, arguments, principal_id=principal_id)

        norm_args = dict(arguments)
        from depcache_mcp.uri_extractor import (
            FS_PATH_KEYS,
            FS_SUBTREE_READ_VERBS,
            _fs_uri_str,
            _normalize_fs_path_str,
        )
        from depcache_mcp.classifier import _tokenize_name

        if extraction.exact_uris and any(u.startswith("fs://") for u in extraction.exact_uris):
            is_subtree_read = bool(set(_tokenize_name(tool_name)) & FS_SUBTREE_READ_VERBS)
            base_str = self.uri_extractor._base_dir_str
            for k, v in list(norm_args.items()):
                if k.lower() in FS_PATH_KEYS and isinstance(v, str) and v.strip():
                    resolved = _normalize_fs_path_str(v.strip(), base_str)
                    norm_args[k] = _fs_uri_str(resolved, is_dir=is_subtree_read)
        return canonical_cache_key(server_id, tool_name, norm_args, principal_id=principal_id)

    def clear(self) -> None:
        """Clear all cached entries, dependency graph state, and adaptive admission statistics."""
        self._store.clear()
        self.dep_graph.clear()
        self.admission.clear()
        self._global_epoch += 1
        self._any_mutation_epoch += 1

    def stats(self) -> dict[str, Any]:
        """Return cache performance, graph, and admission statistics."""
        total_reads = self.hits + self.misses
        hit_rate = (self.hits / total_reads) if total_reads > 0 else 0.0
        return {
            "strategy": self.strategy.value,
            "cache_size": len(self._store),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": hit_rate,
            "bypasses": self.bypasses,
            "admissions": self.admissions,
            "admit_skips": self.admit_skips,
            "mutations": self.mutations,
            "stale_aborts": self.stale_aborts,
            "error_skips": self.error_skips,
            "total_evictions": self.total_evictions,
            "graph": self.dep_graph.stats(),
            "admission": self.admission.stats(),
        }
