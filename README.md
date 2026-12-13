# DepCache-MCP

**Mutation-Aware Dependency-Graph Caching with Proxy-Overhead and Churn-Aware Admission for Model Context Protocol (MCP) Tool Calls** *(Anonymized Artifact for Double-Blind Peer Review)*

## Installation

```bash
pip install -r requirements-lock.txt && pip install --no-build-isolation --no-deps -e .
```

Optional dependency groups in `pyproject.toml`:
- `pip install -e .` — core proxy (`sqlglot`, `httpx`)
- `pip install -e ".[bench]"` — replay benchmark, figure generation, and statistical tests (`numpy`, `scipy`, `matplotlib`)
- `pip install -e ".[dev]"` — automated test suite and coverage (`pytest`, `pytest-asyncio`, `pytest-cov`)

## Quick Start

> **Platform note:** Re-running the full deterministic replay benchmark and the isolated-subprocess Linux `/proc/self/status` `VmRSS` scalability microbenchmark requires **Linux or WSL2**. The Windows PowerShell commands below apply to the optional live-model evaluation runner (`bench/runner_live.py`) only.

```bash
# 1. Run all 89 unit, integration, live-runner mock, and raw-JSONL audit tests (95% coverage)
PYTHONPATH=. pytest -v tests/unit/ tests/integration/ tests/audit_results.py --cov=depcache_mcp

# 2. Re-run the full 60-task x 5-strategy deterministic replay benchmark (v1.4.4)
#    (live local stdio Filesystem & SQLite servers + latency-injected REST + ablations + 100k scalability)
PYTHONPATH=. python3 -m bench.runner_replay

# 3. Regenerate all 4 publication-grade figures (300-DPI PNG + vector Fig1.eps..Fig4.eps)
PYTHONPATH=. python3 scripts/analyze_results.py

# 4. Verify manuscript numbers, abstract word count, BibTeX keys, and double-blind status
PYTHONPATH=. python3 scripts/verify_tex_numbers.py
```

## Optional: Closed-Loop Live LLM Evaluation (`bench/runner_live.py`)

Match the API key, `--api-base` endpoint, and `--model` identifier to your provider (`bench/runner_live.py` defaults to OpenRouter `https://openrouter.ai/api/v1`):

```bash
# Direct OpenAI API (Linux / macOS):
OPENAI_API_KEY="YOUR_OPENAI_KEY" PYTHONPATH=. python3 -m bench.runner_live \
  --api-base "https://api.openai.com/v1" --model "gpt-4o-mini" --per-domain 5 --repetitions 3

# OpenRouter API (Linux / macOS):
OPENROUTER_API_KEY="YOUR_OPENROUTER_KEY" PYTHONPATH=. python3 -m bench.runner_live \
  --api-base "https://openrouter.ai/api/v1" --model "YOUR_PROVIDER/MODEL" --per-domain 5 --repetitions 3
```

Windows PowerShell (Direct OpenAI API):
```powershell
$env:OPENAI_API_KEY = "YOUR_OPENAI_KEY"
$env:PYTHONPATH = "."
python -m bench.runner_live --api-base "https://api.openai.com/v1" --model "gpt-4o-mini" --per-domain 5 --repetitions 3
```

## Repository Structure

- `depcache_mcp/`: Core proxy package targeting the client-originated request/response path of MCP revision `2025-03-26` (`classifier.py`, `uri_extractor.py`, `dep_graph.py`, `admission.py`, `cache_engine.py`, `protocol.py`).
- `bench/`: Three local MCP servers (`fs_server.py` over a synthetic 57-file fixture, `sqlite_server.py` over a 5-table DB, `rest_server.py` over a 25-issue tracker), 60-task replay suite (`tasks/suite_60.py`), `oracle.py`, `runner_replay.py`, and `runner_live.py`.
- `tests/`: 89 automated tests across `tests/unit/` (including `test_audit_regressions.py` and `test_runner_live.py`), `tests/integration/`, and `tests/audit_results.py` (independent raw-JSONL recomputation).
- `requirements-lock.txt`: Exact pinned Python 3.11.2 (validated with `pip 24.2`) runtime and build-backend lockfile (`setuptools==80.9.0`, `wheel==0.45.1`, `httpx==0.23.3`, `sqlglot==30.40.0`, etc.) matching the benchmark host.
- `results/`: Verified v1.4.4 benchmark logs (`summary.json`, `benchmark_60.jsonl`, `task_metrics.jsonl`, `ttl_sweep.json`, `rw_sweep.json`, `latency_ablation.json`, `scalability.json`, `coverage_report.txt`), 450 closed-loop live LLM traces (`live_runs_nim/`, `live_runs_ollama/`), and third-party MCP validation (`third_party_mcp_validation.json`).
- `paper/`: Anonymized LaTeX manuscript (`depcache_mcp_bjit.tex`, `depcache_mcp_bjit.pdf`), editable Word manuscript (`DepCache_MCP_BJIT_Manuscript.docx`), verified BibTeX (`references.bib`), and figure sources (`figures/Fig1.eps`–`Fig4.eps` + 300-DPI PNGs). *(The unblinded Title Page is kept strictly outside this anonymized archive per double-blind review policy.)*
