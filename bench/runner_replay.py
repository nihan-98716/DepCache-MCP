"""Tier-2 deterministic trace-replay benchmark runner using real stdio MCP pipes for FS/SQLite and latency-injected REST."""

from __future__ import annotations

import asyncio
import json
import random
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

from bench.oracle import ShadowOracleHarness
from bench.servers import FilesystemMCPServer, RESTIssueTrackerMCPServer, SQLiteMCPServer
from bench.tasks.suite_60 import BenchmarkTask, load_all_60_tasks
from depcache_mcp import AdmissionConfig, CacheEngine, CacheStrategy, MCPProxy, ResourceURIExtractor
from depcache_mcp.protocol import StdioMCPProxy
from scripts.microbench_phase1 import measure_scalability


def _bootstrap_ci_95(values: list[float], seed: int = 42, n_boot: int = 2000) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    arr = np.array(values, dtype=float)
    if np.all(arr == arr[0]):
        return (round(float(arr[0]), 4), round(float(arr[0]), 4))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (round(float(lo), 4), round(float(hi), 4))


def _safe_wilcoxon(a: list[float], b: list[float]) -> dict[str, Any]:
    diffs = np.array(a, dtype=float) - np.array(b, dtype=float)
    if np.all(np.isclose(diffs, 0.0)):
        return {"statistic": 0.0, "p_value": 1.0, "significant_0_05": False}
    stat, p_val = wilcoxon(diffs, alternative="two-sided", zero_method="wilcox")
    return {
        "statistic": round(float(stat), 4),
        "p_value": float(p_val),
        "significant_0_05": bool(p_val < 0.05),
    }


async def run_single_task(
    task: BenchmarkTask,
    strategy: CacheStrategy,
    work_root: Path,
    *,
    ttl_seconds: float = 30.0,
    simulated_think_s: float = 0.0,
    rest_latency_range: tuple[float, float] = (150.0, 350.0),
    use_stdio_pipes: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute one benchmark task under a given strategy over real stdio MCP pipes (FS/SQLite) or REST."""
    task_dir = work_root / f"{task.task_id}_{strategy.value}_{ttl_seconds}"
    task_dir.mkdir(parents=True, exist_ok=True)

    vclock = {"t": 1000.0}

    def get_clock() -> float:
        return vclock["t"] if simulated_think_s > 0 else time.monotonic()

    stdio_adapter: StdioMCPProxy | None = None

    if task.domain == "fs":
        repo_dir = task_dir / "repo"
        server = FilesystemMCPServer(repo_dir)
        server.reset()
        uri_ext = ResourceURIExtractor(base_dir=server.root_dir)
        oracle_send = server.handle_request
        engine = CacheEngine(strategy=strategy, ttl_seconds=ttl_seconds, uri_extractor=uri_ext, retain_events=False)
        proxy = MCPProxy(engine, server_id="fs")
        if use_stdio_pipes:
            stdio_adapter = StdioMCPProxy(proxy, [sys.executable, "-m", "bench.servers.fs_server", str(repo_dir)])
            await stdio_adapter.start()
            upstream_send = stdio_adapter.send_upstream
        else:
            upstream_send = server.handle_request
    elif task.domain == "sqlite":
        db_file = task_dir / "db.sqlite"
        server = SQLiteMCPServer(db_file)
        server.reset()
        uri_ext = ResourceURIExtractor()
        oracle_send = server.handle_request
        engine = CacheEngine(strategy=strategy, ttl_seconds=ttl_seconds, uri_extractor=uri_ext, retain_events=False)
        proxy = MCPProxy(engine, server_id="sqlite")
        if use_stdio_pipes:
            stdio_adapter = StdioMCPProxy(proxy, [sys.executable, "-m", "bench.servers.sqlite_server", str(db_file)])
            await stdio_adapter.start()
            upstream_send = stdio_adapter.send_upstream
        else:
            upstream_send = server.handle_request
    else:
        server = RESTIssueTrackerMCPServer(
            task_dir / "rest.sqlite",
            min_latency_ms=rest_latency_range[0],
            max_latency_ms=rest_latency_range[1],
            seed=42 + int(task.task_id.split("_")[1]),
        )
        server.reset()
        uri_ext = ResourceURIExtractor()
        engine = CacheEngine(strategy=strategy, ttl_seconds=ttl_seconds, uri_extractor=uri_ext, retain_events=False)
        proxy = MCPProxy(engine, server_id="rest")
        upstream_send = server.handle_request

        async def fast_oracle(msg: dict[str, Any]) -> dict[str, Any]:
            return await server.handle_request(msg, skip_latency=True)

        oracle_send = fast_oracle

    orig_monotonic = time.monotonic
    try:
        oracle = ShadowOracleHarness(proxy, upstream_send, oracle_send=oracle_send)
        await oracle.initialize_and_list_tools()

        task_passed = True
        for turn, step in enumerate(task.steps, start=1):
            if simulated_think_s > 0:
                vclock["t"] += simulated_think_s
                time.monotonic = get_clock  # type: ignore[assignment]
            try:
                resp = await oracle.call_tool(step.tool, step.arguments, task_id=task.task_id, turn=turn)
            finally:
                if simulated_think_s > 0:
                    time.monotonic = orig_monotonic  # type: ignore[assignment]

            if step.check_contains is not None:
                text = json.dumps(resp.get("result", {}))
                if step.check_contains not in text:
                    task_passed = False
    finally:
        if stdio_adapter is not None:
            await stdio_adapter.stop()

    summary = oracle.summary()
    summary["task_id"] = task.task_id
    summary["domain"] = task.domain
    summary["mode"] = task.mode
    summary["strategy"] = strategy.value
    summary["ttl_seconds"] = ttl_seconds
    summary["task_passed"] = task_passed
    summary["avg_proxy_ms"] = round(
        float(np.mean([r.proxy_ms for r in oracle.records])) if oracle.records else 0.0, 4
    )

    raw_records = [
        {
            "task_id": r.task_id,
            "domain": task.domain,
            "mode": task.mode,
            "strategy": r.strategy,
            "server_id": r.server_id,
            "turn": r.turn,
            "tool": r.tool,
            "cache_status": r.cache_status,
            "stale_flag": r.stale_flag,
            "upstream_ms": r.upstream_ms,
            "proxy_ms": r.proxy_ms,
            "total_ms": r.total_ms,
            "tokens_est": r.tokens_est,
        }
        for r in oracle.records
    ]
    return summary, raw_records


async def run_rw_ratio_sweep(work_root: Path) -> list[dict[str, Any]]:
    """Sweep Read:Write ratios (90:10, 70:30, 50:50, 30:70) on 200-call workloads."""
    ratios = [(0.9, 0.1), (0.7, 0.3), (0.5, 0.5), (0.3, 0.7)]
    out_rows: list[dict[str, Any]] = []

    for read_p, write_p in ratios:
        rng = random.Random(100 + int(read_p * 100))
        files = [f"src/services/mod_{i}.py" for i in range(10)]
        workload: list[tuple[str, dict[str, Any]]] = []
        for step_i in range(200):
            target = rng.choice(files)
            if rng.random() < read_p:
                workload.append(("read_file", {"path": target}))
            else:
                workload.append(("write_file", {"path": target, "content": f"v={step_i}\n"}))

        for strat in (
            CacheStrategy.NAIVE_TTL,
            CacheStrategy.FLUSH_ALL,
            CacheStrategy.DEPCACHE,
            CacheStrategy.DEPCACHE_ADAPTIVE,
        ):
            srv = FilesystemMCPServer(work_root / f"rw_{int(read_p*100)}_{strat.value}")
            srv.reset()
            # Set latency_threshold_ms=0.0 in the RW sweep so the churn gate is isolated across ratios
            adm_cfg = AdmissionConfig(overhead_multiplier=0.0, latency_threshold_ms=0.0) if strat == CacheStrategy.DEPCACHE_ADAPTIVE else None
            engine = CacheEngine(
                strategy=strat,
                ttl_seconds=60.0,
                uri_extractor=ResourceURIExtractor(base_dir=srv.root_dir),
                admission_config=adm_cfg,
                retain_events=False,
            )
            proxy = MCPProxy(engine, server_id="fs")
            oracle = ShadowOracleHarness(proxy, srv.handle_request)
            await oracle.initialize_and_list_tools()

            for turn, (tool, args) in enumerate(workload, start=1):
                await oracle.call_tool(tool, args, task_id=f"rw_{int(read_p*100)}", turn=turn)

            s = oracle.summary()
            out_rows.append(
                {
                    "read_ratio": f"{int(read_p*100)}:{int(write_p*100)}",
                    "read_pct": int(read_p * 100),
                    "strategy": strat.value,
                    "hit_rate": s["hit_rate"],
                    "stale_read_rate": s["stale_read_rate"],
                    "hits": s["hits"],
                    "stale_reads": s["stale_reads"],
                    "admissions": s["admissions"],
                    "admit_skips": s["admit_skips"],
                    "evictions": s["evictions"],
                }
            )
    return out_rows



async def run_latency_regime_ablation(work_root: Path) -> list[dict[str, Any]]:
    """Sweep injected upstream delays (no-delay baseline, 0.5ms, 20ms, 250ms) for DepCache vs Adaptive."""
    regimes = [
        ("no_delay_baseline", 0.0),
        ("injected_0.5ms", 0.5),
        ("injected_20ms", 20.0),
        ("injected_250ms", 250.0),
    ]
    out_rows: list[dict[str, Any]] = []
    # 12-call mixed read/write trace across 3 files (10 reads, 2 writes)
    steps = [
        ("read_file", {"path": "src/auth.py"}),
        ("read_file", {"path": "src/config.py"}),
        ("read_file", {"path": "src/auth.py"}),
        ("read_file", {"path": "src/config.py"}),
        ("write_file", {"path": "src/auth.py", "content": "v2"}),
        ("read_file", {"path": "src/auth.py"}),
        ("read_file", {"path": "src/config.py"}),
        ("read_file", {"path": "src/services/mod_0.py"}),
        ("read_file", {"path": "src/services/mod_0.py"}),
        ("write_file", {"path": "src/services/mod_0.py", "content": "v2"}),
        ("read_file", {"path": "src/services/mod_0.py"}),
        ("read_file", {"path": "src/config.py"}),
    ]
    for label, lat_ms in regimes:
        for strat in (CacheStrategy.NO_CACHE, CacheStrategy.DEPCACHE, CacheStrategy.DEPCACHE_ADAPTIVE):
            srv = FilesystemMCPServer(work_root / f"lat_{label}_{strat.value}")
            srv.reset()
            engine = CacheEngine(
                strategy=strat,
                ttl_seconds=60.0,
                uri_extractor=ResourceURIExtractor(base_dir=srv.root_dir),
                retain_events=False,
            )
            proxy = MCPProxy(engine, server_id="fs")

            async def delayed_send(msg: dict[str, Any], _srv=srv, _ms=lat_ms) -> dict[str, Any]:
                if msg.get("method") == "tools/call" and _ms >= 0.5:
                    await asyncio.sleep(_ms / 1000.0)
                return await _srv.handle_request(msg)

            oracle = ShadowOracleHarness(proxy, delayed_send, oracle_send=srv.handle_request)
            await oracle.initialize_and_list_tools()
            for turn, (tool, args) in enumerate(steps, start=1):
                await oracle.call_tool(tool, args, task_id=f"lat_{label}", turn=turn)

            s = oracle.summary()
            out_rows.append(
                {
                    "regime": label,
                    "upstream_ms": lat_ms,
                    "strategy": strat.value,
                    "hit_rate": s["hit_rate"],
                    "stale_read_rate": s["stale_read_rate"],
                    "admissions": s["admissions"],
                    "admit_skips": s["admit_skips"],
                    "total_latency_ms": s["total_latency_ms"],
                }
            )
    return out_rows



WILCOXON_FAMILIES: dict[str, list[str]] = {
    "primary_pooled": [
        "hit_rate_depcache_vs_flush_all",
        "latency_depcache_vs_no_cache",
        "latency_depcache_vs_flush_all",
        "stale_rate_depcache_vs_naive_ttl",
        "latency_adaptive_vs_no_cache",
        "latency_adaptive_vs_flush_all",
        "stale_rate_adaptive_vs_naive_ttl",
        "proxy_overhead_adaptive_vs_depcache",
    ],
    "exploratory_fs_latency": [
        "latency_fs_depcache_vs_no_cache",
        "latency_fs_depcache_vs_flush_all",
        "latency_fs_adaptive_vs_no_cache",
        "latency_fs_adaptive_vs_flush_all",
    ],
    "exploratory_sqlite_latency": [
        "latency_sqlite_depcache_vs_no_cache",
        "latency_sqlite_depcache_vs_flush_all",
        "latency_sqlite_adaptive_vs_no_cache",
        "latency_sqlite_adaptive_vs_flush_all",
    ],
    "exploratory_rest_latency": [
        "latency_rest_depcache_vs_no_cache",
        "latency_rest_depcache_vs_flush_all",
        "latency_rest_adaptive_vs_no_cache",
        "latency_rest_adaptive_vs_flush_all",
    ],
    "exploratory_domain_proxy": [
        "proxy_fs_adaptive_vs_depcache",
        "proxy_sqlite_adaptive_vs_depcache",
        "proxy_rest_adaptive_vs_depcache",
    ],
}


def _holm_step_down(items: list[tuple[str, float]]) -> dict[str, float]:
    """Compute monotone Holm-Bonferroni step-down adjusted p-values."""
    m = len(items)
    ordered = sorted(items, key=lambda x: x[1])
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for idx, (key, p_val) in enumerate(ordered):
        adj = min(1.0, (m - idx) * p_val)
        running_max = max(running_max, adj)
        adjusted[key] = running_max
    return adjusted


def _apply_holm_bonferroni(wilcoxon_tests: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Annotate each Wilcoxon test entry with family, within-family Holm, and global Holm p-values."""
    global_adj = _holm_step_down([(k, float(v["p_value"])) for k, v in wilcoxon_tests.items()])
    for family_name, keys in WILCOXON_FAMILIES.items():
        present = [k for k in keys if k in wilcoxon_tests]
        fam_adj = _holm_step_down([(k, float(wilcoxon_tests[k]["p_value"])) for k in present])
        for k in present:
            p_h = fam_adj[k]
            p_g = global_adj[k]
            wilcoxon_tests[k]["family"] = family_name
            wilcoxon_tests[k]["p_holm"] = p_h
            wilcoxon_tests[k]["significant_holm_0_05"] = bool(p_h < 0.05)
            wilcoxon_tests[k]["p_holm_global"] = p_g
            wilcoxon_tests[k]["significant_holm_global_0_05"] = bool(p_g < 0.05)
    return wilcoxon_tests


async def run_all_benchmarks(results_dir: Path) -> dict[str, Any]:
    """Execute the full Phase 3 benchmark suite (5 strategies, real stdio pipes + REST), ablations, and Wilcoxon stats."""
    results_dir.mkdir(parents=True, exist_ok=True)
    tasks = load_all_60_tasks()

    all_task_summaries: list[dict[str, Any]] = []
    all_raw_records: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="depcache_bench_") as tmp_str:
        work_root = Path(tmp_str)

        # 1. Main 60-task x 5-strategy evaluation over real stdio MCP pipes (FS/SQLite) + REST
        local_tasks = [t for t in tasks if t.domain in ("fs", "sqlite")]
        rest_tasks = [t for t in tasks if t.domain == "rest"]

        for strat in CacheStrategy:
            for task in local_tasks:
                t_sum, recs = await run_single_task(
                    task,
                    strat,
                    work_root,
                    ttl_seconds=30.0,
                    rest_latency_range=(150.0, 350.0),
                    use_stdio_pipes=True,
                )
                all_task_summaries.append(t_sum)
                all_raw_records.extend(recs)

            for i in range(0, len(rest_tasks), 10):
                batch = rest_tasks[i : i + 10]
                batch_out = await asyncio.gather(
                    *[
                        run_single_task(
                            task,
                            strat,
                            work_root,
                            ttl_seconds=30.0,
                            rest_latency_range=(150.0, 350.0),
                            use_stdio_pipes=True,
                        )
                        for task in batch
                    ]
                )
                for t_sum, recs in batch_out:
                    all_task_summaries.append(t_sum)
                    all_raw_records.extend(recs)

        # 2. TTL Sweep (5s, 30s, 60s) with 3.0s simulated LLM inter-turn think time
        ttl_sweep_rows: list[dict[str, Any]] = []
        for ttl in (5.0, 30.0, 60.0):
            ttl_summaries = []
            for task in tasks:
                t_sum, _ = await run_single_task(
                    task,
                    CacheStrategy.NAIVE_TTL,
                    work_root,
                    ttl_seconds=ttl,
                    simulated_think_s=3.0,
                    rest_latency_range=(0.0, 0.0),
                    use_stdio_pipes=False,
                )
                ttl_summaries.append(t_sum)
            total_reads = sum(x["total_reads"] for x in ttl_summaries)
            total_hits = sum(x["hits"] for x in ttl_summaries)
            total_stale = sum(x["stale_reads"] for x in ttl_summaries)
            pass_rate = sum(1 for x in ttl_summaries if x["task_passed"]) / len(ttl_summaries)
            ttl_sweep_rows.append(
                {
                    "ttl_seconds": ttl,
                    "hit_rate": round(total_hits / total_reads, 4) if total_reads else 0.0,
                    "stale_read_rate": round(total_stale / total_reads, 4) if total_reads else 0.0,
                    "stale_reads": total_stale,
                    "task_success_rate": round(pass_rate, 4),
                }
            )

        # 3. Read:Write Ratio Sweep + Latency-Regime Ablation
        rw_sweep_rows = await run_rw_ratio_sweep(work_root)
        latency_ablation_rows = await run_latency_regime_ablation(work_root)

    # 4. Scalability Stress Test (100 -> 100,000 entries)
    scalability_rows = await measure_scalability([100, 1_000, 10_000, 100_000])

    # Write raw JSONL logs
    raw_log_path = results_dir / "benchmark_60.jsonl"
    with raw_log_path.open("w", encoding="utf-8") as fh:
        for rec in all_raw_records:
            fh.write(json.dumps(rec) + "\n")

    task_log_path = results_dir / "task_metrics.jsonl"
    with task_log_path.open("w", encoding="utf-8") as fh:
        for ts in all_task_summaries:
            fh.write(json.dumps(ts) + "\n")

    (results_dir / "ttl_sweep.json").write_text(json.dumps(ttl_sweep_rows, indent=2), encoding="utf-8")
    (results_dir / "rw_sweep.json").write_text(json.dumps(rw_sweep_rows, indent=2), encoding="utf-8")
    (results_dir / "latency_ablation.json").write_text(json.dumps(latency_ablation_rows, indent=2), encoding="utf-8")
    (results_dir / "scalability.json").write_text(json.dumps(scalability_rows, indent=2), encoding="utf-8")

    # 5. Aggregate Strategy Metrics + Paired Wilcoxon Tests + 95% CIs
    by_strat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ts in all_task_summaries:
        by_strat[ts["strategy"]].append(ts)

    for strat_key in by_strat:
        by_strat[strat_key].sort(key=lambda x: x["task_id"])

    no_cache_lat = [x["total_latency_ms"] for x in by_strat["no_cache"]]
    total_no_cache_lat = sum(no_cache_lat)

    strategy_summary: dict[str, Any] = {}
    for strat_key in ("no_cache", "naive_ttl", "flush_all", "depcache", "depcache_adaptive"):
        rows = by_strat[strat_key]
        total_reads = sum(x["total_reads"] for x in rows)
        total_hits = sum(x["hits"] for x in rows)
        total_stale = sum(x["stale_reads"] for x in rows)
        total_admissions = sum(x["admissions"] for x in rows)
        total_admit_skips = sum(x["admit_skips"] for x in rows)
        total_evictions = sum(x["evictions"] for x in rows)
        total_lat = sum(x["total_latency_ms"] for x in rows)
        pass_rate = sum(1 for x in rows if x["task_passed"]) / len(rows)
        hit_rates = [x["hit_rate"] for x in rows]
        lats = [x["total_latency_ms"] for x in rows]
        proxy_ms_list = [x["avg_proxy_ms"] for x in rows]

        domain_stats: dict[str, Any] = {}
        for dom in ("fs", "sqlite", "rest"):
            d_rows = [x for x in rows if x["domain"] == dom]
            d_nc_lat = sum(x["total_latency_ms"] for x in by_strat["no_cache"] if x["domain"] == dom)
            d_lat = sum(x["total_latency_ms"] for x in d_rows)
            d_reads = sum(x["total_reads"] for x in d_rows)
            d_hits = sum(x["hits"] for x in d_rows)
            d_stale = sum(x["stale_reads"] for x in d_rows)
            d_adm = sum(x["admissions"] for x in d_rows)
            d_skip = sum(x["admit_skips"] for x in d_rows)
            d_evict = sum(x["evictions"] for x in d_rows)
            d_proxy = [x["avg_proxy_ms"] for x in d_rows]
            domain_stats[dom] = {
                "hit_rate": round(d_hits / d_reads, 4) if d_reads else 0.0,
                "stale_read_rate": round(d_stale / d_reads, 4) if d_reads else 0.0,
                "latency_reduction_pct": round(((d_nc_lat - d_lat) / d_nc_lat) * 100.0, 2) if d_nc_lat > 0 else 0.0,
                "task_success_rate": round(sum(1 for x in d_rows if x["task_passed"]) / len(d_rows), 4),
                "admissions": d_adm,
                "admit_skips": d_skip,
                "evictions": d_evict,
                "median_proxy_ms": round(float(np.median(d_proxy)), 4) if d_proxy else 0.0,
            }

        mode_stats: dict[str, Any] = {}
        for mode in ("single_agent", "two_agent"):
            m_rows = [x for x in rows if x["mode"] == mode]
            m_nc_lat = sum(x["total_latency_ms"] for x in by_strat["no_cache"] if x["mode"] == mode)
            m_lat = sum(x["total_latency_ms"] for x in m_rows)
            m_reads = sum(x["total_reads"] for x in m_rows)
            m_hits = sum(x["hits"] for x in m_rows)
            mode_stats[mode] = {
                "hit_rate": round(m_hits / m_reads, 4) if m_reads else 0.0,
                "latency_reduction_pct": round(((m_nc_lat - m_lat) / m_nc_lat) * 100.0, 2) if m_nc_lat > 0 else 0.0,
            }

        strategy_summary[strat_key] = {
            "tasks": len(rows),
            "total_calls": sum(x["total_calls"] for x in rows),
            "total_reads": None if strat_key == "no_cache" else total_reads,
            "total_hits": total_hits,
            "total_admissions": total_admissions,
            "total_admit_skips": total_admit_skips,
            "total_evictions": total_evictions,
            "total_stale_reads": total_stale,
            "hit_rate": round(total_hits / total_reads, 4) if total_reads else 0.0,
            "admitted_hit_rate": round(total_hits / (total_reads - total_admit_skips), 4)
            if (total_reads - total_admit_skips) > 0
            else 0.0,
            "hit_rate_ci95": list(_bootstrap_ci_95(hit_rates)),
            "stale_read_rate": round(total_stale / total_reads, 4) if total_reads else 0.0,
            "task_success_rate": round(pass_rate, 4),
            "total_latency_ms": round(total_lat, 2),
            "latency_reduction_pct": round(((total_no_cache_lat - total_lat) / total_no_cache_lat) * 100.0, 2)
            if total_no_cache_lat > 0
            else 0.0,
            "mean_task_latency_ms": round(float(np.mean(lats)), 2),
            "mean_task_latency_ci95": list(_bootstrap_ci_95(lats)),
            "median_proxy_ms": round(float(np.median(proxy_ms_list)), 4),
            "by_domain": domain_stats,
            "by_mode": mode_stats,
        }

    # Paired Wilcoxon tests across all 60 tasks + per-domain latency & proxy-overhead tests
    dep_hr = [x["hit_rate"] for x in by_strat["depcache"]]
    flush_hr = [x["hit_rate"] for x in by_strat["flush_all"]]
    dep_lat = [x["total_latency_ms"] for x in by_strat["depcache"]]
    adp_lat = [x["total_latency_ms"] for x in by_strat["depcache_adaptive"]]
    flush_lat = [x["total_latency_ms"] for x in by_strat["flush_all"]]
    nc_lat = [x["total_latency_ms"] for x in by_strat["no_cache"]]
    dep_stale = [x["stale_read_rate"] for x in by_strat["depcache"]]
    adp_stale = [x["stale_read_rate"] for x in by_strat["depcache_adaptive"]]
    ttl_stale = [x["stale_read_rate"] for x in by_strat["naive_ttl"]]
    dep_proxy = [x["avg_proxy_ms"] for x in by_strat["depcache"]]
    adp_proxy = [x["avg_proxy_ms"] for x in by_strat["depcache_adaptive"]]

    wilcoxon_tests: dict[str, Any] = {
        "hit_rate_depcache_vs_flush_all": _safe_wilcoxon(dep_hr, flush_hr),
        "latency_depcache_vs_no_cache": _safe_wilcoxon(dep_lat, nc_lat),
        "latency_depcache_vs_flush_all": _safe_wilcoxon(dep_lat, flush_lat),
        "stale_rate_depcache_vs_naive_ttl": _safe_wilcoxon(dep_stale, ttl_stale),
        "latency_adaptive_vs_no_cache": _safe_wilcoxon(adp_lat, nc_lat),
        "latency_adaptive_vs_flush_all": _safe_wilcoxon(adp_lat, flush_lat),
        "stale_rate_adaptive_vs_naive_ttl": _safe_wilcoxon(adp_stale, ttl_stale),
        "proxy_overhead_adaptive_vs_depcache": _safe_wilcoxon(adp_proxy, dep_proxy),
    }
    for dom in ("fs", "sqlite", "rest"):
        d_dep = [x["total_latency_ms"] for x in by_strat["depcache"] if x["domain"] == dom]
        d_adp = [x["total_latency_ms"] for x in by_strat["depcache_adaptive"] if x["domain"] == dom]
        d_nc = [x["total_latency_ms"] for x in by_strat["no_cache"] if x["domain"] == dom]
        d_fl = [x["total_latency_ms"] for x in by_strat["flush_all"] if x["domain"] == dom]
        d_dep_p = [x["avg_proxy_ms"] for x in by_strat["depcache"] if x["domain"] == dom]
        d_adp_p = [x["avg_proxy_ms"] for x in by_strat["depcache_adaptive"] if x["domain"] == dom]
        wilcoxon_tests[f"latency_{dom}_depcache_vs_no_cache"] = _safe_wilcoxon(d_dep, d_nc)
        wilcoxon_tests[f"latency_{dom}_depcache_vs_flush_all"] = _safe_wilcoxon(d_dep, d_fl)
        wilcoxon_tests[f"latency_{dom}_adaptive_vs_no_cache"] = _safe_wilcoxon(d_adp, d_nc)
        wilcoxon_tests[f"latency_{dom}_adaptive_vs_flush_all"] = _safe_wilcoxon(d_adp, d_fl)
        wilcoxon_tests[f"proxy_{dom}_adaptive_vs_depcache"] = _safe_wilcoxon(d_adp_p, d_dep_p)

    wilcoxon_tests = _apply_holm_bonferroni(wilcoxon_tests)

    summary_payload = {
        "benchmark_version": "1.4.4",
        "transport": "stdio_pipes_for_fs_sqlite_and_latency_injected_rest",
        "num_tasks": len(tasks),
        "num_raw_calls": len(all_raw_records),
        "strategies": strategy_summary,
        "wilcoxon_tests": wilcoxon_tests,
        "ttl_sweep": ttl_sweep_rows,
        "rw_sweep": rw_sweep_rows,
        "latency_ablation": latency_ablation_rows,
        "scalability": scalability_rows,
    }
    (results_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return summary_payload


def main() -> None:
    results_dir = Path("results")
    summary = asyncio.run(run_all_benchmarks(results_dir))
    print("=== Phase 3 Benchmark Summary (60 Tasks x 5 Strategies, Real Stdio Pipes + REST) ===")
    for name, s in summary["strategies"].items():
        print(
            f"{name:18s} | Hit={s['hit_rate']*100:5.1f}% | Stale={s['stale_read_rate']*100:5.2f}% | "
            f"Pass={s['task_success_rate']*100:5.1f}% | LatRed={s['latency_reduction_pct']:6.2f}% | "
            f"Proxy={s['median_proxy_ms']:.4f} ms | Adm={s['total_admissions']:3d} | Skip={s['total_admit_skips']:3d}"
        )
        for d, dv in s["by_domain"].items():
            print(
                f"   -> {d:6s}: Hit={dv['hit_rate']*100:5.1f}% | Stale={dv['stale_read_rate']*100:5.2f}% | "
                f"LatRed={dv['latency_reduction_pct']:6.2f}% | Proxy={dv['median_proxy_ms']:.4f} ms | "
                f"Adm={dv['admissions']:3d} | Skip={dv['admit_skips']:3d}"
            )
    print("\n=== Read:Write Churn Ablation (DepCache vs. DepCache-Adaptive) ===")
    for row in summary["rw_sweep"]:
        if row["strategy"] in ("depcache", "depcache_adaptive"):
            print(
                f"  R:W={row['read_ratio']} | {row['strategy']:18s} | Hit={row['hit_rate']*100:5.1f}% | "
                f"Stale={row['stale_read_rate']*100:4.2f}% | Adm={row['admissions']:3d} | "
                f"Skip={row['admit_skips']:3d} | Evict={row['evictions']:3d}"
            )
    print("\n=== Latency-Regime Ablation (0.01ms -> 250ms) ===")
    for row in summary["latency_ablation"]:
        print(f"  {row['regime']:18s} | {row['strategy']:18s} | Hit={row['hit_rate']*100:5.1f}% | Adm={row['admissions']:2d} | Skip={row['admit_skips']:2d} | Lat={row['total_latency_ms']:7.2f} ms")
    print("\n=== Paired Wilcoxon Tests ===")
    for k, v in summary["wilcoxon_tests"].items():
        print(f"{k:42s}: p={v['p_value']:.3e} | p_holm={v['p_holm']:.3e} (holm_sig={v['significant_holm_0_05']})")


if __name__ == "__main__":
    main()
