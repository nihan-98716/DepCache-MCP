"""Independent results integrity audit (tests/audit_results.py).

Independently recomputes headline call counts, hit rates, stale-read rates, pooled and per-domain
latency reductions, and Wilcoxon signed-rank tests directly from raw JSONL logs and verifies exact
agreement with results/summary.json.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from scipy.stats import wilcoxon


def test_audit_frozen_phase3_results():
    results_dir = Path("results")
    summary_path = results_dir / "summary.json"
    raw_path = results_dir / "benchmark_60.jsonl"
    task_path = results_dir / "task_metrics.jsonl"

    assert summary_path.exists(), "Missing results/summary.json"
    assert raw_path.exists(), "Missing results/benchmark_60.jsonl"
    assert task_path.exists(), "Missing results/task_metrics.jsonl"

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    raw_rows = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    task_rows = [json.loads(line) for line in task_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    # 1. Exact task, step, and strategy coverage (60 tasks, 692 steps x 5 strategies = 3,460 executions)
    assert summary["num_tasks"] == 60
    assert len(task_rows) == 300
    assert len(raw_rows) == 3460
    assert len(raw_rows) == summary["num_raw_calls"]

    # 2. Zero crashed or malformed telemetry frames
    for r in raw_rows:
        assert r["cache_status"] in {"HIT", "MISS", "BYPASS", "MUTATE", "STALE_ABORT", "ADMIT_SKIP"}
        assert isinstance(r["stale_flag"], bool)
        assert r["proxy_ms"] >= 0.0
        assert r["upstream_ms"] >= 0.0

    # 3. Independent raw-JSONL recomputation of counts, hit rates, stale rates, and latency reductions
    by_strat: dict[str, list[dict]] = defaultdict(list)
    by_strat_dom: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in raw_rows:
        by_strat[r["strategy"]].append(r)
        by_strat_dom[r["strategy"]][r["server_id"]].append(r)

    assert len(by_strat) == 5
    for strat, rows in by_strat.items():
        assert len(rows) == 692, f"Expected 692 executions for {strat}, got {len(rows)}"

    # Verify exact 627 reads + 65 mutations for all non-bypass strategies (no misclassified search_issues!)
    read_statuses = {"HIT", "MISS", "BYPASS", "STALE_ABORT", "ERROR_SKIP", "ADMIT_SKIP"}
    for strat in ("naive_ttl", "flush_all", "depcache", "depcache_adaptive"):
        rows = by_strat[strat]
        reads = [r for r in rows if r["cache_status"] in read_statuses]
        muts = [r for r in rows if r["cache_status"] == "MUTATE"]
        assert len(reads) == 627, f"{strat}: expected 627 reads, got {len(reads)}"
        assert len(muts) == 65, f"{strat}: expected 65 mutations, got {len(muts)}"

        # Confirm every search_issues call was classified as a read, never MUTATE
        search_rows = [r for r in rows if r["tool"] == "search_issues"]
        assert len(search_rows) == 15
        assert all(r["cache_status"] != "MUTATE" for r in search_rows)

        hits = sum(1 for r in reads if r["cache_status"] == "HIT")
        stale = sum(1 for r in reads if r["cache_status"] == "HIT" and r["stale_flag"])
        recomp_hit = hits / len(reads)
        recomp_stale = stale / len(reads)
        assert abs(recomp_hit - summary["strategies"][strat]["hit_rate"]) < 5e-4
        assert abs(recomp_stale - summary["strategies"][strat]["stale_read_rate"]) < 5e-4

    # Independently recompute pooled and per-domain latency reduction vs no_cache
    nc_total_ms = sum(r["total_ms"] for r in by_strat["no_cache"])
    nc_dom_ms = {
        dom: sum(r["total_ms"] for r in by_strat_dom["no_cache"][dom])
        for dom in ("fs", "sqlite", "rest")
    }
    for strat in ("naive_ttl", "flush_all", "depcache", "depcache_adaptive"):
        s_total_ms = sum(r["total_ms"] for r in by_strat[strat])
        recomp_lat_red = (1.0 - s_total_ms / nc_total_ms) * 100.0
        assert abs(recomp_lat_red - summary["strategies"][strat]["latency_reduction_pct"]) < 0.05

        for dom in ("fs", "sqlite", "rest"):
            d_ms = sum(r["total_ms"] for r in by_strat_dom[strat][dom])
            recomp_dom_red = (1.0 - d_ms / nc_dom_ms[dom]) * 100.0
            assert abs(recomp_dom_red - summary["strategies"][strat]["by_domain"][dom]["latency_reduction_pct"]) < 0.05

    # 4. Independently recompute ALL 23 paired Wilcoxon tests from task_metrics.jsonl
    task_map: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in task_rows:
        task_map[row["strategy"]][row["task_id"]] = row
    task_ids = sorted(task_map["no_cache"].keys())
    assert len(task_ids) == 60

    def _recomp_wilcoxon(xs: list[float], ys: list[float]) -> float:
        diffs = [a - b for a, b in zip(xs, ys)]
        if all(abs(d) < 1e-12 for d in diffs):
            return 1.0
        _, p_val = wilcoxon(xs, ys)
        return float(p_val)

    expected_pairs: dict[str, tuple[list[float], list[float]]] = {
        "hit_rate_depcache_vs_flush_all": (
            [task_map["depcache"][tid]["hit_rate"] for tid in task_ids],
            [task_map["flush_all"][tid]["hit_rate"] for tid in task_ids],
        ),
        "latency_depcache_vs_no_cache": (
            [task_map["depcache"][tid]["total_latency_ms"] for tid in task_ids],
            [task_map["no_cache"][tid]["total_latency_ms"] for tid in task_ids],
        ),
        "latency_depcache_vs_flush_all": (
            [task_map["depcache"][tid]["total_latency_ms"] for tid in task_ids],
            [task_map["flush_all"][tid]["total_latency_ms"] for tid in task_ids],
        ),
        "stale_rate_depcache_vs_naive_ttl": (
            [task_map["depcache"][tid]["stale_read_rate"] for tid in task_ids],
            [task_map["naive_ttl"][tid]["stale_read_rate"] for tid in task_ids],
        ),
        "latency_adaptive_vs_no_cache": (
            [task_map["depcache_adaptive"][tid]["total_latency_ms"] for tid in task_ids],
            [task_map["no_cache"][tid]["total_latency_ms"] for tid in task_ids],
        ),
        "latency_adaptive_vs_flush_all": (
            [task_map["depcache_adaptive"][tid]["total_latency_ms"] for tid in task_ids],
            [task_map["flush_all"][tid]["total_latency_ms"] for tid in task_ids],
        ),
        "stale_rate_adaptive_vs_naive_ttl": (
            [task_map["depcache_adaptive"][tid]["stale_read_rate"] for tid in task_ids],
            [task_map["naive_ttl"][tid]["stale_read_rate"] for tid in task_ids],
        ),
        "proxy_overhead_adaptive_vs_depcache": (
            [task_map["depcache_adaptive"][tid]["avg_proxy_ms"] for tid in task_ids],
            [task_map["depcache"][tid]["avg_proxy_ms"] for tid in task_ids],
        ),
    }
    for dom in ("fs", "sqlite", "rest"):
        dom_ids = [tid for tid in task_ids if task_map["no_cache"][tid]["domain"] == dom]
        assert len(dom_ids) == 20
        expected_pairs[f"latency_{dom}_depcache_vs_no_cache"] = (
            [task_map["depcache"][tid]["total_latency_ms"] for tid in dom_ids],
            [task_map["no_cache"][tid]["total_latency_ms"] for tid in dom_ids],
        )
        expected_pairs[f"latency_{dom}_depcache_vs_flush_all"] = (
            [task_map["depcache"][tid]["total_latency_ms"] for tid in dom_ids],
            [task_map["flush_all"][tid]["total_latency_ms"] for tid in dom_ids],
        )
        expected_pairs[f"latency_{dom}_adaptive_vs_no_cache"] = (
            [task_map["depcache_adaptive"][tid]["total_latency_ms"] for tid in dom_ids],
            [task_map["no_cache"][tid]["total_latency_ms"] for tid in dom_ids],
        )
        expected_pairs[f"latency_{dom}_adaptive_vs_flush_all"] = (
            [task_map["depcache_adaptive"][tid]["total_latency_ms"] for tid in dom_ids],
            [task_map["flush_all"][tid]["total_latency_ms"] for tid in dom_ids],
        )
        expected_pairs[f"proxy_{dom}_adaptive_vs_depcache"] = (
            [task_map["depcache_adaptive"][tid]["avg_proxy_ms"] for tid in dom_ids],
            [task_map["depcache"][tid]["avg_proxy_ms"] for tid in dom_ids],
        )

    assert set(expected_pairs.keys()) == set(summary["wilcoxon_tests"].keys())
    assert len(expected_pairs) == 23
    for key, (xs, ys) in expected_pairs.items():
        p_recomp = _recomp_wilcoxon(xs, ys)
        assert abs(p_recomp - summary["wilcoxon_tests"][key]["p_value"]) < 1e-12, (
            f"Wilcoxon p-value mismatch for {key}: {p_recomp} vs {summary['wilcoxon_tests'][key]['p_value']}"
        )

    # 5. Core scientific claims verified on raw-recomputed metrics
    nc = summary["strategies"]["no_cache"]
    dep = summary["strategies"]["depcache"]
    adp = summary["strategies"]["depcache_adaptive"]
    flush = summary["strategies"]["flush_all"]
    ttl = summary["strategies"]["naive_ttl"]

    assert nc["median_proxy_ms"] < 0.02
    assert dep["stale_read_rate"] == 0.0
    assert dep["total_stale_reads"] == 0
    assert dep["task_success_rate"] == 1.0
    assert adp["stale_read_rate"] == 0.0
    assert adp["total_stale_reads"] == 0
    assert adp["task_success_rate"] == 1.0
    assert dep["hit_rate"] > flush["hit_rate"]
    assert ttl["stale_read_rate"] > 0.0
    assert 0.15 <= ttl["task_success_rate"] <= 0.35

    # >35% pooled latency reduction, positive in SQLite & REST, and beating Flush-All in all 3 domains
    assert dep["latency_reduction_pct"] > 35.0
    assert adp["latency_reduction_pct"] > 35.0
    for dom in ("sqlite", "rest"):
        assert dep["by_domain"][dom]["latency_reduction_pct"] > 0.0
        assert adp["by_domain"][dom]["latency_reduction_pct"] > 0.0
    for dom in ("fs", "sqlite", "rest"):
        assert dep["by_domain"][dom]["latency_reduction_pct"] > flush["by_domain"][dom]["latency_reduction_pct"]
        assert adp["by_domain"][dom]["latency_reduction_pct"] > flush["by_domain"][dom]["latency_reduction_pct"]

    # 6. Statistical significance & Holm-Bonferroni multiple-comparison verification
    w = summary["wilcoxon_tests"]

    def _holm_step_down(items: list[tuple[str, float]]) -> dict[str, float]:
        m = len(items)
        ordered = sorted(items, key=lambda x: x[1])
        out: dict[str, float] = {}
        running_max = 0.0
        for idx, (k, p) in enumerate(ordered):
            adj = min(1.0, (m - idx) * p)
            running_max = max(running_max, adj)
            out[k] = running_max
        return out

    # Verify global and within-family Holm-Bonferroni values match raw p-values
    families: dict[str, list[tuple[str, float]]] = defaultdict(list)
    all_pairs: list[tuple[str, float]] = []
    for k, entry in w.items():
        assert "family" in entry and "p_holm" in entry and "significant_holm_0_05" in entry
        assert "p_holm_global" in entry and "significant_holm_global_0_05" in entry
        families[entry["family"]].append((k, float(entry["p_value"])))
        all_pairs.append((k, float(entry["p_value"])))

    recomp_global = _holm_step_down(all_pairs)
    for k, p_g in recomp_global.items():
        assert abs(w[k]["p_holm_global"] - p_g) < 1e-12
        assert w[k]["significant_holm_global_0_05"] is (p_g < 0.05)

    for fam, items in families.items():
        recomp_fam = _holm_step_down(items)
        for k, p_h in recomp_fam.items():
            assert abs(w[k]["p_holm"] - p_h) < 1e-12
            assert w[k]["significant_holm_0_05"] is (p_h < 0.05)

    # Primary pooled, SQLite, REST, and FS DepCache vs Flush-All remain significant after Holm adjustment
    for key in (
        "hit_rate_depcache_vs_flush_all",
        "stale_rate_depcache_vs_naive_ttl",
        "stale_rate_adaptive_vs_naive_ttl",
        "latency_depcache_vs_no_cache",
        "latency_depcache_vs_flush_all",
        "latency_adaptive_vs_no_cache",
        "latency_adaptive_vs_flush_all",
        "proxy_overhead_adaptive_vs_depcache",
        "latency_fs_depcache_vs_flush_all",
        "latency_fs_adaptive_vs_flush_all",
        "latency_sqlite_depcache_vs_no_cache",
        "latency_sqlite_depcache_vs_flush_all",
        "latency_sqlite_adaptive_vs_no_cache",
        "latency_sqlite_adaptive_vs_flush_all",
        "latency_rest_depcache_vs_no_cache",
        "latency_rest_depcache_vs_flush_all",
        "latency_rest_adaptive_vs_no_cache",
        "latency_rest_adaptive_vs_flush_all",
    ):
        assert w[key]["significant_0_05"] is True, f"Expected unadjusted significance for {key}"
        assert w[key]["significant_holm_0_05"] is True, f"Expected Holm-adjusted significance for {key}"

    # Exploratory FS comparisons vs pass-through statistically break even on sub-ms local pipes
    for key in (
        "latency_fs_depcache_vs_no_cache",
        "latency_fs_adaptive_vs_no_cache",
    ):
        assert w[key]["significant_holm_0_05"] is False, f"Expected non-significance after Holm correction for {key}"

    # 7. All ablations present (3 TTLs, 16 RW rows, 12 latency-regime rows, 4 scalability points)
    assert len(summary["ttl_sweep"]) == 3
    assert len(summary["rw_sweep"]) == 16
    assert len(summary["latency_ablation"]) == 12
    assert len(summary["scalability"]) == 4

    rw_30_dep = [r for r in summary["rw_sweep"] if r["read_pct"] == 30 and r["strategy"] == "depcache"][0]
    rw_30_adp = [r for r in summary["rw_sweep"] if r["read_pct"] == 30 and r["strategy"] == "depcache_adaptive"][0]
    assert rw_30_adp["stale_read_rate"] == 0.0
    assert rw_30_adp["admissions"] < rw_30_dep["admissions"] * 0.4
    assert rw_30_adp["admit_skips"] > 0

    lat_inproc_adp = [
        r for r in summary["latency_ablation"] if r["regime"] == "no_delay_baseline" and r["strategy"] == "depcache_adaptive"
    ][0]
    lat_wan_adp = [
        r for r in summary["latency_ablation"] if r["regime"] == "injected_250ms" and r["strategy"] == "depcache_adaptive"
    ][0]
    assert lat_inproc_adp["admit_skips"] > 0
    assert lat_wan_adp["admit_skips"] == 0
    assert lat_wan_adp["hit_rate"] > 0.3
