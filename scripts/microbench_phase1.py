"""Phase 1 microbenchmark: proxy loopback overhead and repeated isolated-process RSS scalability (100 -> 100,000 entries)."""

from __future__ import annotations

import asyncio
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

from depcache_mcp import CacheEngine, CacheStrategy, MCPProxy, ResourceURIExtractor


def _read_process_rss_bytes() -> int:
    """Read current Linux process Resident Set Size (VmRSS) in bytes from /proc/self/status."""
    status_path = Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                # Linux /proc/self/status reports VmRSS in kB (KiB).
                return int(parts[1]) * 1024
    import resource

    # Fallback: ru_maxrss (KiB on Linux, bytes on macOS)
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru * 1024) if sys.platform.startswith("linux") else int(ru)


def _median_and_iqr(values: list[float], digits: int) -> tuple[float, float]:
    """Return (median, IQR = Q3 - Q1) using inclusive quartile interpolation."""
    if not values:
        return 0.0, 0.0
    med = statistics.median(values)
    if len(values) < 2:
        return round(med, digits), 0.0
    q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return round(med, digits), round(q3 - q1, digits)


async def measure_loopback_overhead(iterations: int = 500) -> dict[str, float]:
    """Measure median & p95 proxy overhead on a zero-latency mock loopback MCP server."""
    engine = CacheEngine(
        strategy=CacheStrategy.DEPCACHE,
        uri_extractor=ResourceURIExtractor("/repo"),
        retain_events=False,
    )
    proxy = MCPProxy(engine, server_id="fs")

    async def mock_upstream(msg: dict) -> dict:
        return {"jsonrpc": "2.0", "id": msg.get("id"), "result": {"content": [{"type": "text", "text": "ok"}]}}

    await proxy.handle_message(
        {"jsonrpc": "2.0", "id": 0, "method": "tools/call", "params": {"name": "read_file", "arguments": {"path": "/repo/src/a.py"}}},
        mock_upstream,
    )

    hit_latencies_ms: list[float] = []
    for i in range(1, iterations + 1):
        t0 = time.perf_counter()
        await proxy.handle_message(
            {"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": "read_file", "arguments": {"path": "/repo/src/a.py"}}},
            mock_upstream,
        )
        hit_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    hit_latencies_ms.sort()
    return {
        "median_hit_ms": statistics.median(hit_latencies_ms),
        "p95_hit_ms": hit_latencies_ms[int(0.95 * len(hit_latencies_ms))],
        "mean_hit_ms": statistics.mean(hit_latencies_ms),
    }


async def _measure_single_scale_in_process(n: int) -> dict[str, float]:
    """Measure baseline RSS, post-population RSS (before invalidation), lookup latency, and invalidation latency."""
    engine = CacheEngine(
        strategy=CacheStrategy.DEPCACHE,
        max_entries=n + 10,
        uri_extractor=ResourceURIExtractor("/repo"),
        retain_events=False,
    )

    async def fast_upstream() -> dict:
        return {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": "data"}]}}

    # Warm up code paths before capturing baseline RSS
    await engine.execute_call("fs", "read_file", {"path": "/repo/warmup/init.py"}, fast_upstream)
    engine.clear()
    rss_baseline = _read_process_rss_bytes()

    for i in range(n):
        d = i % 100
        await engine.execute_call("fs", "read_file", {"path": f"/repo/dir_{d}/file_{i}.py"}, fast_upstream)

    # Measure true process RSS immediately after populating N entries, BEFORE invalidation.
    rss_populated = _read_process_rss_bytes()
    rss_delta = max(0, rss_populated - rss_baseline)

    t0 = time.perf_counter()
    for i in range(100):
        d = i % 100
        await engine.execute_call("fs", "read_file", {"path": f"/repo/dir_{d}/file_{i}.py"}, fast_upstream)
    lookup_ms = ((time.perf_counter() - t0) * 1000.0) / 100.0

    t1 = time.perf_counter()
    for i in range(10):
        d = i % 100
        await engine.execute_call("fs", "write_file", {"path": f"/repo/dir_{d}/file_{i}.py"}, fast_upstream)
    inv_ms = ((time.perf_counter() - t1) * 1000.0) / 10.0

    mib = 1024 * 1024
    return {
        "entries": n,
        "avg_lookup_ms": round(lookup_ms, 4),
        "avg_invalidation_ms": round(inv_ms, 4),
        "rss_baseline_mb": round(rss_baseline / mib, 2),
        "rss_populated_mb": round(rss_populated / mib, 2),
        "rss_delta_mb": round(rss_delta / mib, 2),
        "kb_per_entry": round((rss_delta / n) / 1024.0, 2),
    }


async def measure_scalability(
    sizes: list[int] | None = None,
    repeats: int = 5,
) -> list[dict[str, float | int | list[dict[str, float]]]]:
    """Run each cache scale in `repeats` fresh Python subprocesses and report median + IQR."""
    scales = sizes or [100, 1_000, 10_000, 100_000]
    rows: list[dict[str, float | int | list[dict[str, float]]]] = []
    repo_root = str(Path(__file__).resolve().parent.parent)

    for n in scales:
        runs: list[dict[str, float]] = []
        for _ in range(repeats):
            proc = subprocess.run(
                [sys.executable, "-m", "scripts.microbench_phase1", "--single-scale", str(n)],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=True,
            )
            runs.append(json.loads(proc.stdout.strip().splitlines()[-1]))

        lookup_med, lookup_iqr = _median_and_iqr([r["avg_lookup_ms"] for r in runs], 4)
        inv_med, inv_iqr = _median_and_iqr([r["avg_invalidation_ms"] for r in runs], 4)
        base_med, _ = _median_and_iqr([r["rss_baseline_mb"] for r in runs], 2)
        pop_med, _ = _median_and_iqr([r["rss_populated_mb"] for r in runs], 2)
        delta_med, delta_iqr = _median_and_iqr([r["rss_delta_mb"] for r in runs], 2)
        kib_med, kib_iqr = _median_and_iqr([r["kb_per_entry"] for r in runs], 2)

        rows.append(
            {
                "entries": n,
                "repeats": repeats,
                "avg_lookup_ms": lookup_med,
                "lookup_iqr_ms": lookup_iqr,
                "avg_invalidation_ms": inv_med,
                "invalidation_iqr_ms": inv_iqr,
                "rss_baseline_mb": base_med,
                "rss_populated_mb": pop_med,
                "rss_delta_mb": delta_med,
                "rss_delta_iqr_mb": delta_iqr,
                "kb_per_entry": kib_med,
                "kb_per_entry_iqr": kib_iqr,
            }
        )
    return rows


async def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--single-scale":
        n = int(sys.argv[2])
        row = await _measure_single_scale_in_process(n)
        print(json.dumps(row))
        return

    update_results = "--update-results" in sys.argv
    loopback = await measure_loopback_overhead()
    print("=== Loopback Overhead (500 hits) ===")
    print(f"Median: {loopback['median_hit_ms']:.4f} ms | P95: {loopback['p95_hit_ms']:.4f} ms | Mean: {loopback['mean_hit_ms']:.4f} ms")
    print("\n=== Scalability Stress Test (100 -> 100,000 entries, 5x Isolated Process VmRSS, Median [IQR]) ===")
    rows = await measure_scalability([100, 1_000, 10_000, 100_000], repeats=5)
    for r in rows:
        print(
            f"N={r['entries']:>7} | lookup={r['avg_lookup_ms']:.4f} (IQR {r['lookup_iqr_ms']:.4f}) ms | "
            f"invalidate={r['avg_invalidation_ms']:.4f} (IQR {r['invalidation_iqr_ms']:.4f}) ms | "
            f"rss_delta={r['rss_delta_mb']:.2f} (IQR {r['rss_delta_iqr_mb']:.2f}) MB "
            f"({r['kb_per_entry']:.2f} [IQR {r['kb_per_entry_iqr']:.2f}] KiB/entry)"
        )

    if update_results:
        repo_root = Path(__file__).resolve().parent.parent
        scal_path = repo_root / "results" / "scalability.json"
        scal_path.write_text(json.dumps({"repeats": 5, "scalability": rows}, indent=2) + "\n", encoding="utf-8")
        sum_path = repo_root / "results" / "summary.json"
        summary = json.loads(sum_path.read_text(encoding="utf-8"))
        summary["scalability"] = rows
        sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"\nUpdated {scal_path} and {sum_path}['scalability'] (60-task replay untouched).")


if __name__ == "__main__":
    asyncio.run(main())
