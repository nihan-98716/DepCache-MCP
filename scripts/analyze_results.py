"""Phase 4 publication-grade figure generator (300 DPI) from frozen Phase 3 v1.4.4 benchmark logs."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

# Publication typography & semantic palette (Springer BJIT clean blue/teal/slate/coral)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.8,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.3,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    }
)

C_NAVY = "#1E3A5F"
C_TEAL = "#0F766E"
C_AMBER = "#D97706"
C_CORAL = "#DC2626"
C_SLATE = "#64748B"
C_LIGHT = "#F1F5F9"


def _save_fig_png_and_eps(fig: plt.Figure, out_path: Path, fig_num: int) -> None:
    fig.savefig(out_path)
    eps_path = out_path.parent / f"Fig{fig_num}.eps"
    fig.savefig(eps_path, format="eps")


def make_fig1_architecture(out_path: Path) -> None:
    """Figure 1: DepCache-MCP Proxy Architecture & Hierarchical Resource-URI Dependency Graph."""
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.8)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str, tc: str = "#0F172A"):
        rect = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.4,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="top", fontsize=9.0, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center", fontsize=7.8, color="#1E293B", linespacing=1.28)

    def arrow(x1: float, y1: float, x2: float, y2: float, label: str = "", color: str = "#334155", dy: float = 0.12):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, mutation_scale=12),
        )
        if label:
            ax.text(
                (x1 + x2) / 2,
                (y1 + y2) / 2 + dy,
                label,
                ha="center",
                va="center",
                fontsize=7.4,
                color=color,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none", alpha=0.92),
            )

    # Outer proxy container
    proxy_bg = mpatches.FancyBboxPatch(
        (2.15, 0.25),
        6.15,
        4.3,
        boxstyle="round,pad=0.08,rounding_size=0.18",
        facecolor="#F8FAFC",
        edgecolor=C_NAVY,
        linewidth=1.5,
        linestyle="--",
    )
    ax.add_patch(proxy_bg)

    # Left: Agents
    box(0.15, 2.75, 1.65, 1.35, "Agent A / B", "MCP Clients\n(Single or Shared\n2-Agent Session)", "#EFF6FF", C_NAVY, C_NAVY)
    box(0.15, 0.65, 1.65, 1.45, "JSON-RPC 2.0", "stdio / HTTP\ntools/list\ntools/call", "#F1F5F9", C_SLATE, "#334155")

    # Inside Proxy: Pipeline
    box(2.35, 2.85, 1.75, 1.25, "1. Classifier", "Tier-1 Annotations\nTier-2 Verb / SQL\nTier-3 Safe Global", "#E0F2FE", C_NAVY, C_NAVY)
    box(4.35, 2.85, 1.75, 1.25, "2. URI Extractor", "fs:// (realpath)\nsql:// (LRU AST)\napi:// (collection)", "#E0F2FE", C_NAVY, C_NAVY)
    box(6.35, 2.85, 1.75, 1.25, "3. Adaptive Gate", "Break-Even EMA:\nLup >= 2*Lproxy\nChurn: R/(R+W)", "#CCFBF1", C_TEAL, C_TEAL)

    box(2.35, 0.55, 2.65, 1.65, "4. Hierarchical DepGraph", "Exact / Ancestor / Subtree URIs\nHash probe: O(1) expected\nSelective: O(d + k_ev)\nSubtree: O(|U| + k_ev)", "#FEF3C7", C_AMBER, "#92400E")
    box(5.30, 0.55, 2.80, 1.65, "5. Epoch-Guarded Cache", "Canonical SHA-256 Key\nLRU Store + Per-URI Epoch\nPre/Post Epoch Snapshot\n-> STALE_ABORT on race", "#DCFCE7", C_TEAL, "#065F46")

    # Right: MCP Servers
    box(8.65, 2.95, 1.70, 1.15, "Filesystem MCP", "stdio pipe\n57-file Python repo", "#F1F5F9", C_SLATE, "#334155")
    box(8.65, 1.65, 1.70, 1.05, "SQLite MCP", "stdio pipe\n5-table relational DB", "#F1F5F9", C_SLATE, "#334155")
    box(8.65, 0.45, 1.70, 0.95, "REST Issue MCP", "150-350 ms delay\n(in-proc SQLite)", "#F1F5F9", C_SLATE, "#334155")

    # Arrows
    arrow(1.80, 3.45, 2.35, 3.45, "call", C_NAVY, 0.16)
    arrow(4.10, 3.45, 4.35, 3.45, "", C_NAVY)
    arrow(6.10, 3.45, 6.35, 3.45, "", C_TEAL)
    arrow(5.22, 2.85, 3.70, 2.20, "URIs", C_AMBER, 0.10)
    arrow(7.22, 2.85, 6.80, 2.20, "admit?", C_TEAL, 0.08)
    arrow(5.00, 1.38, 5.30, 1.38, "evict", C_CORAL, 0.16)
    arrow(8.10, 3.45, 8.65, 3.45, "miss", C_SLATE, 0.16)
    arrow(8.10, 1.70, 8.65, 2.15, "mutate", C_CORAL, 0.18)
    arrow(8.10, 1.10, 8.65, 0.92, "", C_SLATE)
    arrow(0.97, 2.75, 0.97, 2.10, "", C_SLATE)

    _save_fig_png_and_eps(fig, out_path, 1)
    plt.close(fig)


def make_fig2_main_benchmark(summary: dict, out_path: Path) -> None:
    """Figure 2: Per-domain latency reduction & Single-Agent vs Two-Agent Shared Workspace speedup."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    # Panel (a): Per-domain latency reduction (%) for coherent strategies (0% stale)
    domains = ["fs", "sqlite", "rest", "pooled"]
    dom_labels = ["Filesystem\n(stdio)", "SQLite\n(stdio)", "In-process REST\n(150-350 ms delay)", "Pooled\n(60 Tasks)"]
    strats = [("flush_all", "Flush-All", C_SLATE, "..."), ("depcache", "DepCache", C_NAVY, ""), ("depcache_adaptive", "DepCache-Adaptive", C_TEAL, "///")]

    x = np.arange(len(domains))
    w = 0.25
    for idx, (skey, slabel, col, hatch) in enumerate(strats):
        vals = []
        for d in domains:
            if d == "pooled":
                vals.append(summary["strategies"][skey]["latency_reduction_pct"])
            else:
                vals.append(summary["strategies"][skey]["by_domain"][d]["latency_reduction_pct"])
        bars = ax1.bar(x + (idx - 1) * w, vals, width=w, label=slabel, color=col, hatch=hatch, edgecolor="#1E293B", linewidth=0.6)
        for b_i, (b, v) in enumerate(zip(bars, vals)):
            if v < 0:
                y_pos = v - 1.2
            elif b_i == 1 and idx == 1:
                y_pos = v + 2.4
            elif b_i == 1 and idx == 2:
                y_pos = v + 0.6
            else:
                y_pos = v + (0.8 if idx != 2 else 3.2 if v > 20 else 0.8)
            x_nudge = 0.04 if (b_i == 1 and idx == 2) else (-0.02 if (b_i == 1 and idx == 1) else 0.0)
            ax1.text(b.get_x() + b.get_width() / 2 + x_nudge, y_pos, f"{v:+.1f}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=6.5, fontweight="bold")

    ax1.axhline(0, color="#0F172A", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(dom_labels)
    ax1.set_ylabel("Latency Reduction vs. No-Cache (%)")
    ax1.set_title("(a)", loc="left")
    ax1.set_ylim(-26, 56)
    ax1.legend(loc="upper left", frameon=True, ncol=3, fontsize=7.6)
    ax1.text(
        0.98,
        0.04,
        f"Note: Naive-TTL achieves +{summary['strategies']['naive_ttl']['latency_reduction_pct']:.1f}% lat. red.\nbut suffers {summary['strategies']['naive_ttl']['stale_read_rate']*100:.2f}% stale reads (20% assertion pass)",
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.3,
        color=C_CORAL,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF2F2", edgecolor=C_CORAL, alpha=0.9),
    )

    # Panel (b): Single-Agent vs Two-Agent Shared Workspace
    modes = ["single_agent", "two_agent"]
    mode_labels = ["Single-Agent\n(45 Tasks)", "Interleaved 2-Agent\n(15 Tasks)"]
    x2 = np.arange(len(modes))
    w2 = 0.19
    series = [
        ("flush_all", "hit_rate", "Flush-All Hit%", C_SLATE, ""),
        ("depcache", "hit_rate", "DepCache Hit%", C_NAVY, "..."),
        ("flush_all", "latency_reduction_pct", "Flush-All LatRed%", "#94A3B8", "//"),
        ("depcache", "latency_reduction_pct", "DepCache LatRed%", C_TEAL, "xx"),
    ]
    for idx, (skey, metric, label, col, hatch) in enumerate(series):
        vals = [
            summary["strategies"][skey]["by_mode"][m][metric] * (100.0 if metric == "hit_rate" else 1.0)
            for m in modes
        ]
        bars = ax2.bar(
            x2 + (idx - 1.5) * w2,
            vals,
            width=w2,
            label=label,
            color=col,
            hatch=hatch,
            edgecolor="#1E293B",
            linewidth=0.5,
        )
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(mode_labels)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("(b)", loc="left")
    ax2.set_ylim(0, 68)
    ax2.legend(loc="upper left", frameon=True, ncol=2)

    plt.tight_layout()
    _save_fig_png_and_eps(fig, out_path, 2)
    plt.close(fig)


def make_fig3_ablations(summary: dict, out_path: Path) -> None:
    """Figure 3: Three-panel ablation (Read:Write Churn, TTL Impossibility, Latency Regime)."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.2, 3.7))

    # Panel (a): Read:Write Ratio Sweep (Hit Rate + Admissions Cut at 30:70)
    rw = summary["rw_sweep"]
    ratios = [90, 70, 50, 30]
    r_labels = ["90:10", "70:30", "50:50", "30:70"]
    for skey, label, col, mk in [
        ("flush_all", "Flush-All", C_SLATE, "s"),
        ("depcache", "DepCache", C_NAVY, "o"),
        ("depcache_adaptive", "DepCache-Adp", C_TEAL, "^"),
    ]:
        hrs = [next(r["hit_rate"] * 100 for r in rw if r["read_pct"] == rp and r["strategy"] == skey) for rp in ratios]
        ax1.plot(r_labels, hrs, marker=mk, linewidth=2.0, markersize=6, label=label, color=col)

    dep_30_adm = next(r["admissions"] for r in rw if r["read_pct"] == 30 and r["strategy"] == "depcache")
    adp_30_adm = next(r["admissions"] for r in rw if r["read_pct"] == 30 and r["strategy"] == "depcache_adaptive")
    cut_pct = (1.0 - adp_30_adm / dep_30_adm) * 100.0
    ax1.annotate(
        f"-{cut_pct:.1f}% admissions\n({dep_30_adm}->{adp_30_adm})",
        xy=("30:70", 5.3),
        xytext=("50:50", 14),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2),
        fontsize=7.3,
        fontweight="bold",
        color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FDFA", edgecolor=C_TEAL),
    )
    ax1.set_xlabel("Read : Write Ratio")
    ax1.set_ylabel("Read Hit Rate (%)")
    ax1.set_title("(a)", loc="left")
    ax1.set_ylim(0, 92)
    ax1.legend(loc="upper right", frameon=True)

    # Panel (b): TTL Sweep (Hit Rate vs Task Success Rate)
    ttl_rows = summary["ttl_sweep"]
    ttls = [f"{int(r['ttl_seconds'])}s" for r in ttl_rows]
    t_hit = [r["hit_rate"] * 100 for r in ttl_rows]
    t_pass = [r["task_success_rate"] * 100 for r in ttl_rows]
    t_stale = [r["stale_read_rate"] * 100 for r in ttl_rows]
    x_t = np.arange(len(ttls))
    ax2.bar(x_t - 0.18, t_hit, width=0.34, label="Naive-TTL Hit%", color=C_AMBER, hatch="///", edgecolor="#1E293B", linewidth=0.6)
    ax2.bar(x_t + 0.18, t_pass, width=0.34, label="Assertion Pass%", color=C_CORAL, hatch="...", edgecolor="#1E293B", linewidth=0.6)
    for i in range(len(ttls)):
        ax2.text(x_t[i] - 0.18, t_hit[i] + 2, f"{t_hit[i]:.1f}%", ha="center", fontsize=7.3, fontweight="bold")
        ax2.text(x_t[i] + 0.18, t_pass[i] + 2, f"{t_pass[i]:.0f}%", ha="center", fontsize=7.3, fontweight="bold")
        ax2.text(x_t[i], 3.5, f"stale:{t_stale[i]:.1f}%", ha="center", fontsize=6.8, color="#FFFFFF", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.15", facecolor="#334155", edgecolor="none", alpha=0.85))
    ax2.set_xticks(x_t)
    ax2.set_xticklabels(ttls)
    ax2.set_xlabel("Static TTL (3s LLM Think Time)")
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("(b)", loc="left")
    ax2.set_ylim(0, 114)
    ax2.legend(loc="upper right", frameon=True)

    # Panel (c): Latency-Regime Ablation (Speedup % vs No-Cache)
    lat_rows = summary["latency_ablation"]
    regimes = ["no_delay_baseline", "injected_0.5ms", "injected_20ms", "injected_250ms"]
    reg_labels = ["No-delay", "0.5 ms\ninj.", "20 ms\ninj.", "250 ms\ninj."]
    dep_speed, adp_speed = [], []
    for reg in regimes:
        nc_l = next(r["total_latency_ms"] for r in lat_rows if r["regime"] == reg and r["strategy"] == "no_cache")
        dp_l = next(r["total_latency_ms"] for r in lat_rows if r["regime"] == reg and r["strategy"] == "depcache")
        ad_l = next(r["total_latency_ms"] for r in lat_rows if r["regime"] == reg and r["strategy"] == "depcache_adaptive")
        dep_speed.append(((nc_l - dp_l) / nc_l) * 100.0)
        adp_speed.append(((nc_l - ad_l) / nc_l) * 100.0)

    x_r = np.arange(len(regimes))
    ax3.bar(x_r - 0.19, dep_speed, width=0.36, label="DepCache", color=C_NAVY, edgecolor="#1E293B", linewidth=0.6)
    ax3.bar(x_r + 0.19, adp_speed, width=0.36, label="DepCache-Adp", color=C_TEAL, hatch="///", edgecolor="#1E293B", linewidth=0.6)
    ax3.axhline(0, color="#0F172A", linewidth=0.9)
    min_val = min(dep_speed + adp_speed)
    for i in range(len(regimes)):
        for offset, val in [(-0.19, dep_speed[i]), (0.19, adp_speed[i])]:
            ax3.text(
                x_r[i] + offset,
                val + (2.5 if val >= 0 else -2.5),
                f"{val:+.0f}%",
                ha="center",
                va="bottom" if val >= 0 else "top",
                fontsize=6.5,
                fontweight="bold",
            )
    ax3.set_xticks(x_r)
    ax3.set_xticklabels(reg_labels, fontsize=8.0)
    ax3.set_xlabel("Injected Upstream Delay")
    ax3.set_ylabel("Latency Change vs. No-Cache (%)")
    ax3.set_title("(c)", loc="left")
    ax3.set_ylim(min(-92, min_val - 18), 58)
    ax3.legend(loc="lower right", frameon=True, fontsize=8.0)

    plt.tight_layout()
    _save_fig_png_and_eps(fig, out_path, 3)
    plt.close(fig)


def make_fig4_scalability(summary: dict, out_path: Path) -> None:
    """Figure 4: 100 -> 100,000 entry lookup/invalidation latency (5-run median +/- IQR/2) and linear RAM scaling."""
    sc = summary["scalability"]
    ns = [r["entries"] for r in sc]
    lookups = [r["avg_lookup_ms"] for r in sc]
    lookups_err = [r.get("lookup_iqr_ms", 0.0) / 2.0 for r in sc]
    inv = [r["avg_invalidation_ms"] for r in sc]
    inv_err = [r.get("invalidation_iqr_ms", 0.0) / 2.0 for r in sc]
    mems = [r["rss_delta_mb"] for r in sc]
    mems_err = [r.get("rss_delta_iqr_mb", 0.0) / 2.0 for r in sc]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.6))

    ax1.errorbar(
        ns, lookups, yerr=lookups_err, marker="o", linewidth=2.2, markersize=6.5,
        capsize=3.5, elinewidth=1.1, label="Cache Lookup (O(1) hash probe)", color=C_NAVY,
    )
    ax1.errorbar(
        ns, inv, yerr=inv_err, marker="s", linewidth=2.2, markersize=6.5,
        capsize=3.5, elinewidth=1.1, label="Selective Invalidation O(d + k_ev)", color=C_TEAL, linestyle="--",
    )
    for x_v, y_l, el, y_i, ei in zip(ns, lookups, lookups_err, inv, inv_err):
        ax1.text(x_v, y_l + el + 0.003, f"{y_l:.3f}", ha="center", va="bottom", fontsize=7.5, color=C_NAVY, fontweight="bold")
        ax1.text(x_v, y_i - ei - 0.003, f"{y_i:.3f}", ha="center", va="top", fontsize=7.5, color=C_TEAL, fontweight="bold")
    ax1.set_xscale("log")
    ax1.set_xticks(ns)
    ax1.set_xticklabels(["100", "1k", "10k", "100k"])
    ax1.set_xlabel("Cached Entries N (log scale)")
    ax1.set_ylabel("Median Operation Time (ms, ±IQR/2)")
    ax1.set_title("(a)", loc="left")
    ax1.set_ylim(0.02, 0.105)
    ax1.legend(loc="upper left", frameon=True)

    bars = ax2.bar(
        ["100", "1k", "10k", "100k"], mems, yerr=mems_err, capsize=3.5,
        width=0.52, color=C_NAVY, edgecolor="#1E293B", linewidth=0.6,
    )
    for b, m, em in zip(bars, mems, mems_err):
        ax2.text(b.get_x() + b.get_width() / 2, m + em + 3.0, f"{m:.2f} MB", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.set_xlabel("Cached Entries N")
    ax2.set_ylabel("Median Process RSS Delta (MB, 5 runs)")
    ax2.set_title("(b)", loc="left")
    ax2.set_ylim(0, 190)

    plt.tight_layout()
    _save_fig_png_and_eps(fig, out_path, 4)
    plt.close(fig)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    summary = json.loads((repo_root / "results" / "summary.json").read_text(encoding="utf-8"))

    fig_dir = repo_root / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    inter_dir = repo_root.parent / "artifacts" / "file_generation" / "ttl=63d" / "intermediate"
    inter_dir.mkdir(parents=True, exist_ok=True)

    f1 = fig_dir / "fig1_architecture_depgraph.png"
    f2 = fig_dir / "fig2_main_benchmark_and_modes.png"
    f3 = fig_dir / "fig3_ablations_rw_ttl_latency.png"
    f4 = fig_dir / "fig4_scalability_100k.png"

    make_fig1_architecture(f1)
    make_fig2_main_benchmark(summary, f2)
    make_fig3_ablations(summary, f3)
    make_fig4_scalability(summary, f4)

    for f in (f1, f2, f3, f4):
        shutil.copy2(f, inter_dir / f.name)
        print("Generated:", f.resolve())


if __name__ == "__main__":
    main()
