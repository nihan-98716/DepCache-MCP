"""Unit tests for AdaptiveAdmissionController and CacheStrategy.DEPCACHE_ADAPTIVE."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from depcache_mcp import (
    AdaptiveAdmissionController,
    AdmissionConfig,
    CacheEngine,
    CacheStrategy,
)


def _ok(val: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": str(val)}]}}


def test_admission_controller_ema_and_fast_bypass():
    ctrl = AdaptiveAdmissionController(
        AdmissionConfig(latency_threshold_ms=1.0, ema_alpha=0.5, latency_warmup_calls=2)
    )
    assert ctrl.should_fast_bypass("fs", "read_file") is False
    ctrl.observe_read_latency("fs", "read_file", 0.3)
    assert ctrl.should_fast_bypass("fs", "read_file") is False  # only 1 obs
    ctrl.observe_read_latency("fs", "read_file", 0.4)
    assert ctrl.should_fast_bypass("fs", "read_file") is True
    assert ctrl.tool_ema_ms("fs", "read_file") == pytest.approx(0.35, rel=1e-3)

    # Latency spike causes automatic recovery out of fast bypass
    ctrl.observe_read_latency("fs", "read_file", 5.0)
    assert ctrl.should_fast_bypass("fs", "read_file") is False


def test_admission_controller_churn_gate_and_recovery():
    ctrl = AdaptiveAdmissionController(
        AdmissionConfig(overhead_multiplier=0.0, latency_threshold_ms=0.0, churn_threshold=0.45, churn_decay=0.85, min_uri_observations=4)
    )
    uri = {"fs:///repo/hot.py"}
    # Warmup under min_uri_observations -> still admits
    ctrl.observe_write_uris(uri)
    ctrl.observe_write_uris(uri)
    ctrl.observe_write_uris(uri)
    admit, reason = ctrl.should_admit("fs", "read_file", uri)
    assert admit is True and reason == "admit"

    # 4th write pushes obs >= 4 and ratio == 0.0 < 0.45 -> reject on churn
    ctrl.observe_write_uris(uri)
    admit, reason = ctrl.should_admit("fs", "read_file", uri)
    assert admit is False and reason == "churn"

    # Sustained reads recover ratio above 0.45 via exponential decay
    for _ in range(8):
        ctrl.observe_read_uris(uri)
    assert ctrl.uri_read_ratio("fs:///repo/hot.py") > 0.45
    admit, reason = ctrl.should_admit("fs", "read_file", uri)
    assert admit is True and reason == "admit"


@pytest.mark.asyncio
async def test_engine_adaptive_bypasses_sub_ms_local_tool():
    engine = CacheEngine(
        strategy=CacheStrategy.DEPCACHE_ADAPTIVE,
        admission_config=AdmissionConfig(latency_threshold_ms=2.0, latency_warmup_calls=2),
    )
    calls = 0

    async def fast_upstream():
        nonlocal calls
        calls += 1
        return _ok(f"v{calls}")

    # 5 calls to a sub-ms tool -> all skipped, 0 admissions, fast-path bypasses engaged after warmup
    for i in range(5):
        resp = await engine.execute_call("fs", "read_file", {"path": "a.py"}, fast_upstream, turn=i + 1)
        assert resp["result"]["content"][0]["text"] == f"v{i + 1}"

    assert calls == 5
    assert engine.admissions == 0
    assert engine.admit_skips == 5
    assert engine.admission.latency_bypasses >= 3
    assert len(engine._store) == 0


@pytest.mark.asyncio
async def test_engine_adaptive_caches_slow_tool_and_invalidates_soundly():
    engine = CacheEngine(
        strategy=CacheStrategy.DEPCACHE_ADAPTIVE,
        admission_config=AdmissionConfig(latency_threshold_ms=5.0, latency_warmup_calls=2),
    )
    state = {"val": "v1"}
    reads = 0

    async def slow_read():
        nonlocal reads
        reads += 1
        await asyncio.sleep(0.01)  # ~10 ms > 5 ms threshold
        return _ok(state["val"])

    async def write_fn():
        state["val"] = "v2"
        return _ok("written")

    r1 = await engine.execute_call("rest", "get_issue", {"id": 1}, slow_read, turn=1)
    assert r1["result"]["content"][0]["text"] == "v1"
    assert engine.last_event.cache_status == "MISS"
    assert engine.admissions == 1

    # Second read hits cache (no upstream call)
    r2 = await engine.execute_call("rest", "get_issue", {"id": 1}, slow_read, turn=2)
    assert r2["result"]["content"][0]["text"] == "v1"
    assert engine.last_event.cache_status == "HIT"
    assert reads == 1

    # Mutation invalidates cached entry -> next read sees fresh v2 (0% stale)
    await engine.execute_call("rest", "update_issue", {"id": 1, "title": "new"}, write_fn, turn=3)
    r3 = await engine.execute_call("rest", "get_issue", {"id": 1}, slow_read, turn=4)
    assert r3["result"]["content"][0]["text"] == "v2"
    assert engine.last_event.cache_status == "MISS"
    assert reads == 2


@pytest.mark.asyncio
async def test_engine_adaptive_recovers_when_fast_tool_slows_down():
    engine = CacheEngine(
        strategy=CacheStrategy.DEPCACHE_ADAPTIVE,
        admission_config=AdmissionConfig(latency_threshold_ms=5.0, ema_alpha=0.8, latency_warmup_calls=2),
    )
    slow_mode = {"on": False}
    upstream_calls = 0

    async def variable_upstream():
        nonlocal upstream_calls
        upstream_calls += 1
        if slow_mode["on"]:
            await asyncio.sleep(0.015)  # ~15 ms
        return _ok("payload")

    # 3 fast calls -> enter fast-path bypass
    for i in range(3):
        await engine.execute_call("fs", "read_file", {"path": "x.py"}, variable_upstream, turn=i + 1)
    assert engine.admission.latency_bypasses >= 1
    assert engine.admissions == 0

    # Tool slows down -> bypassed call observes 15ms, lifts EMA > 5ms -> next call caches and subsequent call hits
    slow_mode["on"] = True
    await engine.execute_call("fs", "read_file", {"path": "x.py"}, variable_upstream, turn=4)
    await engine.execute_call("fs", "read_file", {"path": "x.py"}, variable_upstream, turn=5)
    assert engine.admissions >= 1
    prev_calls = upstream_calls
    await engine.execute_call("fs", "read_file", {"path": "x.py"}, variable_upstream, turn=6)
    assert engine.last_event.cache_status == "HIT"
    assert upstream_calls == prev_calls


@pytest.mark.asyncio
async def test_engine_adaptive_selective_churn_rejection():
    """High-churn URI is rejected while low-churn sibling URI continues to cache and hit."""
    engine = CacheEngine(
        strategy=CacheStrategy.DEPCACHE_ADAPTIVE,
        admission_config=AdmissionConfig(overhead_multiplier=0.0, latency_threshold_ms=0.0, churn_threshold=0.45, min_uri_observations=4),
    )

    async def ok_fn():
        return _ok("data")

    # Hammer hot.py with 5 writes
    for i in range(5):
        await engine.execute_call("fs", "write_file", {"path": "hot.py", "content": str(i)}, ok_fn, turn=i + 1)

    # Reading hot.py should ADMIT_SKIP due to churn
    await engine.execute_call("fs", "read_file", {"path": "hot.py"}, ok_fn, turn=6)
    assert engine.last_event.cache_status == "ADMIT_SKIP"
    assert engine.admission.churn_rejects == 1

    # Reading cold.py should admit and hit normally
    await engine.execute_call("fs", "read_file", {"path": "cold.py"}, ok_fn, turn=7)
    assert engine.last_event.cache_status == "MISS"
    await engine.execute_call("fs", "read_file", {"path": "cold.py"}, ok_fn, turn=8)
    assert engine.last_event.cache_status == "HIT"


@pytest.mark.asyncio
async def test_engine_adaptive_epoch_concurrency_guard_prevents_stale_fill():
    """Concurrent mutation during in-flight read triggers STALE_ABORT under DEPCACHE_ADAPTIVE."""
    engine = CacheEngine(
        strategy=CacheStrategy.DEPCACHE_ADAPTIVE,
        admission_config=AdmissionConfig(overhead_multiplier=0.0, latency_threshold_ms=0.0),
    )
    read_started = asyncio.Event()
    allow_read_finish = asyncio.Event()

    async def slow_read():
        read_started.set()
        await allow_read_finish.wait()
        return _ok("old_value")

    async def fast_write():
        return _ok("updated")

    read_task = asyncio.create_task(
        engine.execute_call("fs", "read_file", {"path": "race.py"}, slow_read, turn=1)
    )
    await read_started.wait()
    await engine.execute_call("fs", "write_file", {"path": "race.py", "content": "new"}, fast_write, turn=2)
    allow_read_finish.set()
    await read_task

    assert engine.stale_aborts == 1
    assert len(engine._store) == 0


@pytest.mark.asyncio
async def test_engine_adaptive_error_response_not_admitted_and_clear_resets():
    engine = CacheEngine(
        strategy=CacheStrategy.DEPCACHE_ADAPTIVE,
        admission_config=AdmissionConfig(overhead_multiplier=0.0, latency_threshold_ms=0.0),
    )

    async def err_fn():
        return {"jsonrpc": "2.0", "id": 1, "error": {"code": -32000, "message": "boom"}}

    await engine.execute_call("rest", "get_issue", {"id": 99}, err_fn, turn=1)
    assert engine.last_event.cache_status == "ERROR_SKIP"
    assert engine.admissions == 0
    assert engine.admission.tool_ema_ms("rest", "get_issue") is None

    engine.clear()
    st = engine.stats()
    assert st["cache_size"] == 0
    assert st["admission"]["tracked_tools"] == 0
