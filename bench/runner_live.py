"""Research-grade live closed-loop LLM agent evaluation runner with independent end-state grading.

Supports any OpenAI-compatible chat-completions endpoint (OpenAI, OpenRouter, Gemini OpenAI-compat,
Groq, vLLM) across balanced Filesystem, SQLite, and REST MCP tasks, persisting full per-task JSONL
traces, token usage, shadow-oracle coherence metrics, and independent disk/DB end-state grades.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from bench.oracle import ShadowOracleHarness
from bench.servers import FilesystemMCPServer, RESTIssueTrackerMCPServer, SQLiteMCPServer
from depcache_mcp import CacheEngine, CacheStrategy, MCPProxy, ResourceURIExtractor

SYSTEM_PROMPT = (
    "You are an autonomous software and data assistant. Use the provided MCP tools to inspect the "
    "workspace, perform every requested modification accurately, verify the updated state with a "
    "follow-up read, and report the verified result concisely in your final answer."
)


@dataclass(frozen=True)
class LiveEvalTask:
    """Self-contained live LLM task with an independent disk/database end-state grader."""

    task_id: str
    domain: str  # "fs", "sqlite", "rest"
    prompt: str
    expected_answer_substrings: tuple[str, ...]
    grader: Callable[[Path], tuple[bool, str]]


def _grade_fs_contains(rel_path: str, required_substrings: tuple[str, ...]) -> Callable[[Path], tuple[bool, str]]:
    def _grade(work_dir: Path) -> tuple[bool, str]:
        target = work_dir / "repo" / rel_path
        if not target.exists():
            return False, f"Missing expected file: {rel_path}"
        content = target.read_text(encoding="utf-8")
        missing = [s for s in required_substrings if s not in content]
        if missing:
            return False, f"{rel_path} missing expected substrings: {missing}"
        return True, f"Verified {rel_path} contains all required markers"

    return _grade


def _grade_sqlite_query(
    sql: str, expected_substrings: tuple[str, ...]
) -> Callable[[Path], tuple[bool, str]]:
    def _grade(work_dir: Path) -> tuple[bool, str]:
        db_path = work_dir / "db.sqlite"
        if not db_path.exists():
            return False, "Missing SQLite database file"
        conn = sqlite3.connect(db_path)
        try:
            rows = conn.execute(sql).fetchall()
        finally:
            conn.close()
        serialized = json.dumps(rows)
        missing = [s for s in expected_substrings if s not in serialized]
        if missing:
            return False, f"SQLite end-state check `{sql}` returned {serialized}; missing {missing}"
        return True, f"Verified SQLite end-state rows={len(rows)}"

    return _grade


def _grade_rest_query(
    sql: str, expected_substrings: tuple[str, ...]
) -> Callable[[Path], tuple[bool, str]]:
    def _grade(work_dir: Path) -> tuple[bool, str]:
        db_path = work_dir / "rest.sqlite"
        if not db_path.exists():
            return False, "Missing REST issue-tracker database file"
        conn = sqlite3.connect(db_path)
        try:
            rows = conn.execute(sql).fetchall()
        finally:
            conn.close()
        serialized = json.dumps(rows)
        missing = [s for s in expected_substrings if s not in serialized]
        if missing:
            return False, f"REST end-state check `{sql}` returned {serialized}; missing {missing}"
        return True, f"Verified REST end-state rows={len(rows)}"

    return _grade


def build_live_eval_suite(
    *,
    per_domain: int = 3,
    domains: tuple[str, ...] = ("fs", "sqlite", "rest"),
) -> list[LiveEvalTask]:
    """Build a balanced multi-domain live LLM evaluation suite with independent end-state graders."""
    fs_tasks = [
        LiveEvalTask(
            task_id="live_fs_01",
            domain="fs",
            prompt=(
                "Inspect `src/config.py` and `src/services/mod_0.py`. Update `src/services/mod_0.py` "
                "so it includes the comment `# LIVE_PATCH_01` and returns `x * 2`, then re-read "
                "`src/services/mod_0.py` and `src/config.py` to verify the patch and report `LIVE_PATCH_01`."
            ),
            expected_answer_substrings=("LIVE_PATCH_01",),
            grader=_grade_fs_contains("src/services/mod_0.py", ("LIVE_PATCH_01", "x * 2")),
        ),
        LiveEvalTask(
            task_id="live_fs_02",
            domain="fs",
            prompt=(
                "List `src/utils`, read `src/auth.py`, and create a new helper file `src/utils/live_helper.py` "
                "containing `HELPER_TAG = 'LIVE_HELPER_02'`. Then list `src/utils` and read `src/utils/live_helper.py` "
                "to confirm it exists, and include `LIVE_HELPER_02` in your final response."
            ),
            expected_answer_substrings=("LIVE_HELPER_02",),
            grader=_grade_fs_contains("src/utils/live_helper.py", ("LIVE_HELPER_02",)),
        ),
        LiveEvalTask(
            task_id="live_fs_03",
            domain="fs",
            prompt=(
                "Read `src/pricing.py` and `src/config.py`. Append a line `# PRICING_AUDIT_03` to `src/pricing.py`, "
                "re-read `src/pricing.py` and `src/config.py` to confirm the update, and mention `PRICING_AUDIT_03`."
            ),
            expected_answer_substrings=("PRICING_AUDIT_03",),
            grader=_grade_fs_contains("src/pricing.py", ("PRICING_AUDIT_03",)),
        ),
        LiveEvalTask(
            task_id="live_fs_04",
            domain="fs",
            prompt=(
                "Inspect `src/models/mod_1.py` and `src/router.py`. Update `src/models/mod_1.py` to add "
                "`# MODEL_FIX_04`, re-read both files to verify, and report `MODEL_FIX_04`."
            ),
            expected_answer_substrings=("MODEL_FIX_04",),
            grader=_grade_fs_contains("src/models/mod_1.py", ("MODEL_FIX_04",)),
        ),
        LiveEvalTask(
            task_id="live_fs_05",
            domain="fs",
            prompt=(
                "Read `README.md` and `docs/guide_0.md`. Write `docs/live_summary_05.md` containing "
                "`SUMMARY_MARKER_05`, then list `docs` and read `docs/live_summary_05.md` to confirm."
            ),
            expected_answer_substrings=("SUMMARY_MARKER_05",),
            grader=_grade_fs_contains("docs/live_summary_05.md", ("SUMMARY_MARKER_05",)),
        ),
    ]

    sql_tasks = [
        LiveEvalTask(
            task_id="live_sql_01",
            domain="sqlite",
            prompt=(
                "List the tables, inspect `users` (id=1) and `orders` (id=1), then update `orders` setting "
                "`status = 'live_verified_01'` where `id = 1`. Re-query `orders` (id=1) and `users` (id=1) "
                "to verify the new status and report `live_verified_01`."
            ),
            expected_answer_substrings=("live_verified_01",),
            grader=_grade_sqlite_query("SELECT status FROM orders WHERE id = 1", ("live_verified_01",)),
        ),
        LiveEvalTask(
            task_id="live_sql_02",
            domain="sqlite",
            prompt=(
                "Query `products` for `id = 2` and count `users`. Update `products` to set `stock = 777` "
                "for `id = 2`, then re-query `products` for `id = 2` and `users` count to confirm and report `777`."
            ),
            expected_answer_substrings=("777",),
            grader=_grade_sqlite_query("SELECT stock FROM products WHERE id = 2", ("777",)),
        ),
        LiveEvalTask(
            task_id="live_sql_03",
            domain="sqlite",
            prompt=(
                "Inspect `list_tables`, insert a row into `audit_logs` with `entity = 'live_check'` and "
                "`action = 'audit_ok_03'`, then query `audit_logs` for `action = 'audit_ok_03'` and confirm."
            ),
            expected_answer_substrings=("audit_ok_03",),
            grader=_grade_sqlite_query(
                "SELECT entity, action FROM audit_logs WHERE action = 'audit_ok_03'",
                ("live_check", "audit_ok_03"),
            ),
        ),
        LiveEvalTask(
            task_id="live_sql_04",
            domain="sqlite",
            prompt=(
                "List tables, create a new table `live_metrics (id INTEGER PRIMARY KEY, label TEXT)`, "
                "re-run `list_tables` to verify `live_metrics` appears, and report `live_metrics`."
            ),
            expected_answer_substrings=("live_metrics",),
            grader=_grade_sqlite_query(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='live_metrics'",
                ("live_metrics",),
            ),
        ),
        LiveEvalTask(
            task_id="live_sql_05",
            domain="sqlite",
            prompt=(
                "Query `users` where `id = 3` and `orders` where `id = 3`. Update `users` to set "
                "`tier = 'enterprise_05'` for `id = 3`, re-query `users` (id=3), and report `enterprise_05`."
            ),
            expected_answer_substrings=("enterprise_05",),
            grader=_grade_sqlite_query("SELECT tier FROM users WHERE id = 3", ("enterprise_05",)),
        ),
    ]

    rest_tasks = [
        LiveEvalTask(
            task_id="live_rest_01",
            domain="rest",
            prompt=(
                "List open issues and fetch issue #1 and issue #2. Update issue #1 to set "
                "`status = 'closed'` and `title = 'Live Resolved #1'`. Re-fetch issue #1 and issue #2 "
                "to verify the update and include `Live Resolved #1` in your final response."
            ),
            expected_answer_substrings=("Live Resolved #1",),
            grader=_grade_rest_query(
                "SELECT status, title FROM issues WHERE id = 1", ("closed", "Live Resolved #1")
            ),
        ),
        LiveEvalTask(
            task_id="live_rest_02",
            domain="rest",
            prompt=(
                "Search issues for `'Component 1'` and inspect issue #5. Create a new open issue with "
                "`title = 'Live Regression #02'` and `body = 'Found during live eval'`. Re-run "
                "`search_issues` for `'Live Regression'` to confirm it was created and report `Live Regression #02`."
            ),
            expected_answer_substrings=("Live Regression #02",),
            grader=_grade_rest_query(
                "SELECT title, status FROM issues WHERE title = 'Live Regression #02'",
                ("Live Regression #02", "open"),
            ),
        ),
        LiveEvalTask(
            task_id="live_rest_03",
            domain="rest",
            prompt=(
                "Fetch issue #4 and issue #6. Update issue #4 to set `title = 'Live Triaged #03'` and "
                "`status = 'closed'`, then list closed issues and re-fetch issue #6 to confirm."
            ),
            expected_answer_substrings=("Live Triaged #03",),
            grader=_grade_rest_query(
                "SELECT status, title FROM issues WHERE id = 4", ("closed", "Live Triaged #03")
            ),
        ),
        LiveEvalTask(
            task_id="live_rest_04",
            domain="rest",
            prompt=(
                "Inspect issue #7 and list open issues. Create a new open issue titled `'Live Escalation #04'` "
                "with body `'Escalated'`, then list open issues to confirm and report `Live Escalation #04`."
            ),
            expected_answer_substrings=("Live Escalation #04",),
            grader=_grade_rest_query(
                "SELECT title FROM issues WHERE title = 'Live Escalation #04'",
                ("Live Escalation #04",),
            ),
        ),
        LiveEvalTask(
            task_id="live_rest_05",
            domain="rest",
            prompt=(
                "Fetch issue #8 and issue #9. Update issue #8 setting `status = 'closed'` and "
                "`title = 'Live Fixed #05'`, then re-fetch issue #8 and issue #9 to verify."
            ),
            expected_answer_substrings=("Live Fixed #05",),
            grader=_grade_rest_query(
                "SELECT status, title FROM issues WHERE id = 8", ("closed", "Live Fixed #05")
            ),
        ),
    ]

    by_domain = {"fs": fs_tasks, "sqlite": sql_tasks, "rest": rest_tasks}
    selected: list[LiveEvalTask] = []
    for dom in domains:
        if dom not in by_domain:
            raise ValueError(f"Unknown domain: {dom}")
        selected.extend(by_domain[dom][:per_domain])
    return selected


def _build_server_and_extractor(
    domain: str, work_dir: Path, *, rest_latency_ms: tuple[float, float] = (150.0, 350.0)
) -> tuple[Any, ResourceURIExtractor]:
    if domain == "fs":
        server = FilesystemMCPServer(work_dir / "repo")
        server.reset()
        return server, ResourceURIExtractor(base_dir=server.root_dir)
    if domain == "sqlite":
        server = SQLiteMCPServer(work_dir / "db.sqlite")
        server.reset()
        return server, ResourceURIExtractor()
    server = RESTIssueTrackerMCPServer(
        work_dir / "rest.sqlite",
        min_latency_ms=rest_latency_ms[0],
        max_latency_ms=rest_latency_ms[1],
    )
    server.reset()
    return server, ResourceURIExtractor()


def _normalize_input_schema(schema: dict[str, Any] | None) -> dict[str, Any]:
    """Ensure OpenAI-compatible JSON Schema always carries root type='object'."""
    normalized = dict(schema or {})
    normalized.setdefault("type", "object")
    normalized.setdefault("properties", {})
    return normalized


async def run_live_agent_task(
    task: LiveEvalTask,
    strategy: CacheStrategy,
    *,
    model: str,
    api_base: str,
    api_key: str,
    work_dir: Path,
    temperature: float = 0.0,
    max_turns: int = 16,
    repetition: int = 1,
    rest_latency_ms: tuple[float, float] = (150.0, 350.0),
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Run one live OpenAI-compatible tool-calling LLM task with shadow oracle & end-state grading."""
    t_wall_start = time.perf_counter()
    test_date_utc = datetime.now(timezone.utc).isoformat()
    work_dir.mkdir(parents=True, exist_ok=True)

    server, uri_ext = _build_server_and_extractor(
        task.domain, work_dir, rest_latency_ms=rest_latency_ms
    )
    engine = CacheEngine(strategy=strategy, uri_extractor=uri_ext, retain_events=True)
    proxy = MCPProxy(engine, server_id=task.domain)
    oracle = ShadowOracleHarness(proxy, server.handle_request)
    await oracle.initialize_and_list_tools()

    tools_spec = [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": f"MCP tool {t['name']}",
                "parameters": _normalize_input_schema(t.get("inputSchema")),
            },
        }
        for t in server.TOOLS
    ]

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task.prompt},
    ]

    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    llm_ms = 0.0
    llm_turns = 0
    resolved_model = model
    final_answer = ""
    errors: list[str] = []
    tool_trace: list[dict[str, Any]] = []
    terminated_reason = "max_turns"

    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(timeout=90.0)
    try:
        for turn in range(1, max_turns + 1):
            llm_turns += 1
            t_llm = time.perf_counter()
            try:
                resp = await client.post(
                    f"{api_base.rstrip('/')}/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": model,
                        "messages": messages,
                        "tools": tools_spec,
                        "temperature": temperature,
                    },
                )
                resp.raise_for_status()
                body = resp.json()
            except Exception as exc:
                errors.append(f"turn {turn} LLM error: {exc}")
                terminated_reason = "error"
                break
            finally:
                llm_ms += (time.perf_counter() - t_llm) * 1000.0

            if isinstance(body.get("model"), str):
                resolved_model = body["model"]

            usage = body.get("usage") or {}
            prompt_tokens += int(usage.get("prompt_tokens") or 0)
            completion_tokens += int(usage.get("completion_tokens") or 0)
            total_tokens += int(
                usage.get("total_tokens")
                or (int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0))
            )

            choice = body["choices"][0]["message"]
            messages.append(choice)
            tool_calls = choice.get("tool_calls") or []
            if not tool_calls:
                final_answer = str(choice.get("content") or "")
                terminated_reason = "completed"
                break

            for tc in tool_calls:
                fn = tc["function"]
                raw_args = fn.get("arguments") or "{}"
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except json.JSONDecodeError as exc:
                    errors.append(f"turn {turn} bad tool args for {fn.get('name')}: {exc}")
                    args = {}

                mcp_resp = await oracle.call_tool(
                    fn["name"], args, task_id=task.task_id, turn=turn
                )
                ev = engine.last_event
                last_rec = oracle.records[-1] if oracle.records else None
                tool_trace.append(
                    {
                        "turn": turn,
                        "tool": fn["name"],
                        "arguments": args,
                        "tool_class": ev.tool_class if ev else None,
                        "cache_status": ev.cache_status if ev else None,
                        "upstream_ms": round(ev.upstream_ms, 4) if ev else 0.0,
                        "proxy_ms": round(ev.proxy_ms, 4) if ev else 0.0,
                        "stale_read": bool(last_rec.stale_flag) if last_rec else False,
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": json.dumps(mcp_resp.get("result", {})),
                    }
                )
    finally:
        if owns_client:
            await client.aclose()

    end_state_passed, end_state_detail = task.grader(work_dir)
    answer_passed = all(sub in final_answer for sub in task.expected_answer_substrings)
    task_passed = bool(end_state_passed and answer_passed and not errors)

    oracle_summary = oracle.summary()
    total_wall_ms = (time.perf_counter() - t_wall_start) * 1000.0
    tool_total_ms = sum(ev.upstream_ms + ev.proxy_ms for ev in engine.events)
    proxy_total_ms = sum(ev.proxy_ms for ev in engine.events)

    return {
        "task_id": task.task_id,
        "domain": task.domain,
        "strategy": strategy.value,
        "repetition": repetition,
        "test_date_utc": test_date_utc,
        "provider_api_base": api_base,
        "model_requested": model,
        "model_resolved": resolved_model,
        "temperature": temperature,
        "max_turns": max_turns,
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt": task.prompt,
        "terminated_reason": terminated_reason,
        "llm_turns": llm_turns,
        "tool_calls_count": len(tool_trace),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "total_wall_ms": round(total_wall_ms, 3),
        "llm_ms": round(llm_ms, 3),
        "tool_total_ms": round(tool_total_ms, 3),
        "proxy_total_ms": round(proxy_total_ms, 4),
        "hits": engine.hits,
        "misses": engine.misses,
        "hit_rate": round(engine.stats()["hit_rate"], 4),
        "mutations": engine.mutations,
        "stale_reads": oracle_summary["stale_reads"],
        "stale_read_rate": round(oracle_summary["stale_read_rate"], 4),
        "end_state_passed": end_state_passed,
        "end_state_detail": end_state_detail,
        "answer_passed": answer_passed,
        "task_passed": task_passed,
        "final_answer": final_answer,
        "errors": errors,
        "tool_trace": tool_trace,
    }


def summarize_live_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-task live LLM records by strategy and domain."""
    by_strat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_strat_dom: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for rec in records:
        by_strat[rec["strategy"]].append(rec)
        by_strat_dom[rec["strategy"]][rec["domain"]].append(rec)

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        if n == 0:
            return {}
        total_hits = sum(r["hits"] for r in rows)
        total_reads = sum(r["hits"] + r["misses"] for r in rows)
        total_stale = sum(r["stale_reads"] for r in rows)
        return {
            "runs": n,
            "task_pass_rate": round(sum(1 for r in rows if r["task_passed"]) / n, 4),
            "end_state_pass_rate": round(sum(1 for r in rows if r["end_state_passed"]) / n, 4),
            "hit_rate": round(total_hits / total_reads, 4) if total_reads else 0.0,
            "stale_reads": total_stale,
            "stale_read_rate": round(total_stale / total_reads, 4) if total_reads else 0.0,
            "mean_tool_total_ms": round(sum(r["tool_total_ms"] for r in rows) / n, 3),
            "mean_wall_ms": round(sum(r["total_wall_ms"] for r in rows) / n, 3),
            "mean_total_tokens": round(sum(r["total_tokens"] for r in rows) / n, 1),
            "error_runs": sum(1 for r in rows if r["errors"]),
        }

    return {
        "total_runs": len(records),
        "strategies": {s: _agg(rows) for s, rows in by_strat.items()},
        "by_strategy_and_domain": {
            s: {d: _agg(drows) for d, drows in dmap.items()}
            for s, dmap in by_strat_dom.items()
        },
    }


async def run_live_benchmark(
    *,
    model: str,
    api_base: str,
    api_key: str,
    out_dir: Path,
    per_domain: int = 3,
    domains: tuple[str, ...] = ("fs", "sqlite", "rest"),
    strategies: tuple[CacheStrategy, ...] = tuple(CacheStrategy),
    repetitions: int = 1,
    temperature: float = 0.0,
    max_turns: int = 16,
    rest_latency_ms: tuple[float, float] = (150.0, 350.0),
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Execute the balanced live LLM suite and persist live_tasks.jsonl + live_summary.json."""
    tasks = build_live_eval_suite(per_domain=per_domain, domains=domains)
    run_id = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ")
    run_dir = out_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = run_dir / "live_tasks.jsonl"
    summary_path = run_dir / "live_summary.json"

    records: list[dict[str, Any]] = []
    for rep in range(1, repetitions + 1):
        for task in tasks:
            for strat in strategies:
                work_dir = run_dir / "workspaces" / f"rep{rep}_{task.task_id}_{strat.value}"
                rec = await run_live_agent_task(
                    task,
                    strat,
                    model=model,
                    api_base=api_base,
                    api_key=api_key,
                    work_dir=work_dir,
                    temperature=temperature,
                    max_turns=max_turns,
                    repetition=rep,
                    rest_latency_ms=rest_latency_ms,
                    http_client=http_client,
                )
                records.append(rec)
                with jsonl_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")

    summary = summarize_live_records(records)
    summary["run_id"] = run_id
    summary["model_requested"] = model
    summary["provider_api_base"] = api_base
    summary["temperature"] = temperature
    summary["per_domain"] = per_domain
    summary["domains"] = list(domains)
    summary["repetitions"] = repetitions
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _resolve_api_key(api_base: str, api_key_env: str | None = None) -> tuple[str | None, str]:
    """Select the API key matching the configured provider endpoint or explicit --api-key-env."""
    if api_key_env:
        return os.getenv(api_key_env), api_key_env

    lower = api_base.lower()
    if "openrouter.ai" in lower:
        return os.getenv("OPENROUTER_API_KEY"), "OPENROUTER_API_KEY"
    if "api.openai.com" in lower:
        return os.getenv("OPENAI_API_KEY"), "OPENAI_API_KEY"
    if "groq.com" in lower:
        return os.getenv("GROQ_API_KEY"), "GROQ_API_KEY"
    if "generativelanguage.googleapis.com" in lower:
        return os.getenv("GEMINI_API_KEY"), "GEMINI_API_KEY"
    if "anthropic.com" in lower:
        return os.getenv("ANTHROPIC_API_KEY"), "ANTHROPIC_API_KEY"

    for env_name in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "GROQ_API_KEY"):
        val = os.getenv(env_name)
        if val:
            return val, env_name
    return None, "OPENAI_API_KEY"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DepCache-MCP Live LLM Evaluation Runner")
    parser.add_argument("--per-domain", type=int, default=3, help="Tasks per domain (1-5)")
    parser.add_argument("--domains", default="fs,sqlite,rest", help="Comma-separated domains")
    parser.add_argument(
        "--strategies",
        default="no_cache,naive_ttl,flush_all,depcache,depcache_adaptive",
        help="Comma-separated CacheStrategy values",
    )
    parser.add_argument("--repetitions", type=int, default=1, help="Repetitions per task/strategy")
    parser.add_argument("--temperature", type=float, default=0.0, help="LLM sampling temperature")
    parser.add_argument("--max-turns", type=int, default=16, help="Max LLM turns per task")
    parser.add_argument("--model", default=os.getenv("LLM_MODEL", "google/gemini-2.5-flash"))
    parser.add_argument("--api-base", default=os.getenv("LLM_API_BASE", "https://openrouter.ai/api/v1"))
    parser.add_argument("--api-key-env", default=None, help="Explicit env var name holding the API key")
    parser.add_argument("--out-dir", default="results/live_runs", help="Output directory for live runs")
    return parser.parse_args()


async def main() -> None:
    args = _parse_args()
    api_key, expected_env = _resolve_api_key(args.api_base, args.api_key_env)
    if not api_key:
        print(f"No API key found in environment variable {expected_env} for endpoint {args.api_base}.")
        return

    domains = tuple(d.strip() for d in args.domains.split(",") if d.strip())
    strategies = tuple(CacheStrategy(s.strip()) for s in args.strategies.split(",") if s.strip())
    summary = await run_live_benchmark(
        model=args.model,
        api_base=args.api_base,
        api_key=api_key,
        out_dir=Path(args.out_dir),
        per_domain=args.per_domain,
        domains=domains,
        strategies=strategies,
        repetitions=args.repetitions,
        temperature=args.temperature,
        max_turns=args.max_turns,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
