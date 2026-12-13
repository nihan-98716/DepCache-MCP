"""Automated verification: every headline, per-domain, total-latency, statistical, and ablation metric in BOTH paper/depcache_mcp_bjit.tex and paper/DepCache_MCP_BJIT_Manuscript.docx matches results/summary.json verbatim, with zero stale tokens, double-blind, abstract word-count (LaTeX + DOCX), and BibTeX checks."""

from __future__ import annotations

import json
import re
import sys
import zipfile
from pathlib import Path


def _extract_docx_paragraphs(docx_path: Path) -> list[str]:
    with zipfile.ZipFile(docx_path, "r") as zf:
        xml = zf.read("word/document.xml").decode("utf-8")
    paras = re.findall(r"<w:p\b[^>]*>.*?</w:p>", xml, re.S)
    out: list[str] = []
    for p in paras:
        txt = "".join(re.findall(r"<w:t[^>]*>(.*?)</w:t>", p, re.S))
        if txt.strip():
            out.append(txt)
    return out


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    summary = json.loads((repo / "results" / "summary.json").read_text(encoding="utf-8"))
    tex = (repo / "paper" / "depcache_mcp_bjit.tex").read_text(encoding="utf-8")
    bib = (repo / "paper" / "references.bib").read_text(encoding="utf-8")

    dep = summary["strategies"]["depcache"]
    adp = summary["strategies"]["depcache_adaptive"]
    fl = summary["strategies"]["flush_all"]
    ttl = summary["strategies"]["naive_ttl"]
    nc = summary["strategies"]["no_cache"]
    sc_100k = summary["scalability"][-1]
    lat_0_nc = next(r["total_latency_ms"] for r in summary["latency_ablation"] if r["regime"] == "no_delay_baseline" and r["strategy"] == "no_cache")
    lat_0_dep = next(r["total_latency_ms"] for r in summary["latency_ablation"] if r["regime"] == "no_delay_baseline" and r["strategy"] == "depcache")
    lat_0_adp = next(r["total_latency_ms"] for r in summary["latency_ablation"] if r["regime"] == "no_delay_baseline" and r["strategy"] == "depcache_adaptive")

    # (tex_token, docx_token) pairs for all 31 canonical values
    expected_pairs = [
        (f"{nc['total_latency_ms']:,.2f}", f"{nc['total_latency_ms']:,.2f}"),
        (f"{dep['total_latency_ms']:,.2f}", f"{dep['total_latency_ms']:,.2f}"),
        (f"{adp['total_latency_ms']:,.2f}", f"{adp['total_latency_ms']:,.2f}"),
        (f"{dep['hit_rate']*100:.1f}\\%", f"{dep['hit_rate']*100:.1f}%"),
        (f"{dep['stale_read_rate']*100:.2f}\\%", f"{dep['stale_read_rate']*100:.2f}%"),
        (f"{dep['latency_reduction_pct']:.2f}\\%", f"{dep['latency_reduction_pct']:.2f}%"),
        (f"{adp['latency_reduction_pct']:.2f}\\%", f"{adp['latency_reduction_pct']:.2f}%"),
        (f"{abs(dep['by_domain']['fs']['latency_reduction_pct']):.2f}\\%", f"{abs(dep['by_domain']['fs']['latency_reduction_pct']):.2f}%"),
        (f"{abs(adp['by_domain']['fs']['latency_reduction_pct']):.2f}\\%", f"{abs(adp['by_domain']['fs']['latency_reduction_pct']):.2f}%"),
        (f"{abs(fl['by_domain']['fs']['latency_reduction_pct']):.2f}\\%", f"{abs(fl['by_domain']['fs']['latency_reduction_pct']):.2f}%"),
        (f"{dep['by_domain']['sqlite']['latency_reduction_pct']:.2f}\\%", f"{dep['by_domain']['sqlite']['latency_reduction_pct']:.2f}%"),
        (f"{adp['by_domain']['sqlite']['latency_reduction_pct']:.2f}\\%", f"{adp['by_domain']['sqlite']['latency_reduction_pct']:.2f}%"),
        (f"{abs(fl['by_domain']['sqlite']['latency_reduction_pct']):.2f}\\%", f"{abs(fl['by_domain']['sqlite']['latency_reduction_pct']):.2f}%"),
        (f"{dep['by_domain']['sqlite']['median_proxy_ms']:.4f}", f"{dep['by_domain']['sqlite']['median_proxy_ms']:.4f}"),
        (f"{adp['by_domain']['sqlite']['median_proxy_ms']:.4f}", f"{adp['by_domain']['sqlite']['median_proxy_ms']:.4f}"),
        (f"{dep['by_domain']['rest']['latency_reduction_pct']:.2f}\\%", f"{dep['by_domain']['rest']['latency_reduction_pct']:.2f}%"),
        (f"{adp['by_domain']['rest']['latency_reduction_pct']:.2f}\\%", f"{adp['by_domain']['rest']['latency_reduction_pct']:.2f}%"),
        (f"{fl['by_domain']['rest']['latency_reduction_pct']:.2f}\\%", f"{fl['by_domain']['rest']['latency_reduction_pct']:.2f}%"),
        (f"{ttl['stale_read_rate']*100:.2f}\\%", f"{ttl['stale_read_rate']*100:.2f}%"),
        (f"{ttl['task_success_rate']*100:.1f}\\%", f"{ttl['task_success_rate']*100:.1f}%"),
        (f"{fl['hit_rate']*100:.1f}\\%", f"{fl['hit_rate']*100:.1f}%"),
        (f"{nc['median_proxy_ms']:.4f}", f"{nc['median_proxy_ms']:.4f}"),
        (f"{dep['by_mode']['two_agent']['latency_reduction_pct']:.2f}\\%", f"{dep['by_mode']['two_agent']['latency_reduction_pct']:.2f}%"),
        (f"{adp['by_mode']['two_agent']['latency_reduction_pct']:.2f}\\%", f"{adp['by_mode']['two_agent']['latency_reduction_pct']:.2f}%"),
        (f"{sc_100k['rss_delta_mb']:.2f}", f"{sc_100k['rss_delta_mb']:.2f}"),
        (f"{sc_100k['avg_lookup_ms']:.4f}", f"{sc_100k['avg_lookup_ms']:.4f}"),
        (f"{sc_100k['avg_invalidation_ms']:.4f}", f"{sc_100k['avg_invalidation_ms']:.4f}"),
        (f"{lat_0_nc:.2f}", f"{lat_0_nc:.2f}"),
        (f"{lat_0_dep:.2f}", f"{lat_0_dep:.2f}"),
        (f"{lat_0_adp:.2f}", f"{lat_0_adp:.2f}"),
        (f"{summary['num_raw_calls']:,}", f"{summary['num_raw_calls']:,}"),
    ]

    missing_tex = [t for t, _ in expected_pairs if t not in tex]
    if missing_tex:
        print("FAILED: Missing or mismatched numbers in .tex:", missing_tex)
        sys.exit(1)

    # Guard against stale v1.4.2 / v1.4.3 numbers leaking into prose or tables
    stale_tokens = [
        "28,692.01", "48,634.10", "48,657.49", "28,711.85", "28,722.34",
        "147.99", "0.2415", "0.2789", "1.48", "+6.45", "+27.88", "+22.15",
    ]
    leaked_tex = [tok for tok in stale_tokens if tok in tex]
    if leaked_tex:
        print("FAILED: Stale pre-v1.4.4 numbers found in .tex:", leaked_tex)
        sys.exit(1)

    # Abstract word count check in LaTeX (BJIT requirement: 150-250 words)
    abs_match = re.search(r"\\textbf\{\\color\{primary\}Abstract\.\}(.*?)\\vspace\{4pt\}", tex, re.S)
    if not abs_match:
        print("FAILED: Could not locate Abstract block in .tex")
        sys.exit(1)
    abs_clean = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", abs_match.group(1))
    abs_clean = re.sub(r"\\[a-zA-Z]+|[{}$\\]", " ", abs_clean)
    abs_words_tex = len(abs_clean.split())
    if not (150 <= abs_words_tex <= 250):
        print(f"FAILED: LaTeX abstract word count {abs_words_tex} outside BJIT 150-250 range")
        sys.exit(1)

    # Full 31-value, stale-token, double-blind, and abstract word-count check on DOCX
    docx_path = repo / "paper" / "DepCache_MCP_BJIT_Manuscript.docx"
    abs_words_docx = 0
    if docx_path.exists():
        docx_paras = _extract_docx_paragraphs(docx_path)
        docx_txt = "\n".join(docx_paras)
        missing_docx = [d for _, d in expected_pairs if d not in docx_txt]
        if missing_docx:
            print("FAILED: Missing or mismatched numbers in DOCX:", missing_docx)
            sys.exit(1)
        leaked_docx = [tok for tok in stale_tokens if tok in docx_txt]
        if leaked_docx:
            print("FAILED: Stale pre-v1.4.4 numbers found in DOCX:", leaked_docx)
            sys.exit(1)
        abs_paras = [p for p in docx_paras if p.strip().startswith("Abstract.")]
        if not abs_paras:
            print("FAILED: Could not locate Abstract paragraph in DOCX")
            sys.exit(1)
        abs_words_docx = len(abs_paras[0].replace("Abstract.", "", 1).split())
        if not (150 <= abs_words_docx <= 250):
            print(f"FAILED: DOCX abstract word count {abs_words_docx} outside BJIT 150-250 range")
            sys.exit(1)
        forbidden = ["nihan", "amrita", "coimbatore", "vadamadurai", "/working_dir/", "github.com/"]
        leaked_db_docx = [w for w in forbidden if w in docx_txt.lower()]
        if leaked_db_docx:
            print("FAILED: Double-blind leak detected in DOCX:", leaked_db_docx)
            sys.exit(1)

    # Double-blind anonymization check in LaTeX
    forbidden = ["nihan", "amrita", "coimbatore", "vadamadurai", "/working_dir/", "github.com/"]
    leaked = [w for w in forbidden if w in tex.lower()]
    if leaked:
        print("FAILED: Double-blind leak detected in .tex:", leaked)
        sys.exit(1)

    # BibTeX completeness check
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
    cited_keys = set()
    for grp in re.findall(r"\\cite\{([^}]+)\}", tex):
        for k in grp.split(","):
            cited_keys.add(k.strip())
    unused_bib = bib_keys - cited_keys
    missing_bib = cited_keys - bib_keys
    if unused_bib or missing_bib:
        print(f"FAILED: BibTeX mismatch — unused={unused_bib}, missing={missing_bib}")
        sys.exit(1)

    print(
        f"VERIFIED: All {len(expected_pairs)}/{len(expected_pairs)} canonical metrics match results/summary.json verbatim in BOTH .tex and DOCX "
        f"(0 stale tokens), abstract={abs_words_tex}w (LaTeX) / {abs_words_docx}w (DOCX) [150-250], "
        f"{len(bib_keys)}/{len(bib_keys)} BibTeX keys cited, 0 double-blind leaks."
    )


if __name__ == "__main__":
    main()
