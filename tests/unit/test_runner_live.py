"""Offline end-to-end tests for bench/runner_live.py using a mocked OpenAI-compatible LLM transport."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from bench.runner_live import build_live_eval_suite, run_live_agent_task, run_live_benchmark
from depcache_mcp import CacheStrategy


def _make_scripted_llm_transport(scripts_by_marker: dict[str, list[dict[str, Any]]]) -> httpx.MockTransport:
    """Return an httpx.MockTransport simulating an OpenAI-compatible tool-calling LLM."""
    turn_counters: dict[str, int] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        messages = body["messages"]
        user_prompt = next(m["content"] for m in messages if m["role"] == "user")
        matched_key = next(k for k in scripts_by_marker if k in user_prompt)
        # Count how many assistant turns have already occurred in this conversation
        assistant_turns = sum(1 for m in messages if m["role"] == "assistant")
        script = scripts_by_marker[matched_key]
        turn_counters[matched_key] = assistant_turns
        msg = script[min(assistant_turns, len(script) - 1)]
        return httpx.Response(
            200,
            json={
                "id": f"chatcmpl-{assistant_turns}",
                "model": body["model"] + "-2026-01",
                "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 35, "total_tokens": 155},
            },
        )

    return httpx.MockTransport(handler)


def test_build_live_eval_suite_is_balanced_across_all_three_domains():
    suite = build_live_eval_suite(per_domain=3)
    assert len(suite) == 9
    assert [t.domain for t in suite].count("fs") == 3
    assert [t.domain for t in suite].count("sqlite") == 3
    assert [t.domain for t in suite].count("rest") == 3


@pytest.mark.asyncio
async def test_live_benchmark_end_to_end_persists_jsonl_and_grades_end_state(tmp_path: Path):
    """Verify full live benchmark across FS, SQLite, REST with independent disk/DB grading and JSONL output."""
    scripts = {
        "LIVE_PATCH_01": [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "src/services/mod_0.py"})}},
                    {"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "src/config.py"})}},
                ],
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c3",
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps(
                                {
                                    "path": "src/services/mod_0.py",
                                    "content": "# LIVE_PATCH_01\ndef compute_0(x: int) -> int:\n    return x * 2\n",
                                }
                            ),
                        },
                    },
                ],
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "c4", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "src/services/mod_0.py"})}},
                    {"id": "c5", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "src/config.py"})}},
                ],
            },
            {"role": "assistant", "content": "Patched src/services/mod_0.py with LIVE_PATCH_01 and verified."},
        ],
        "live_verified_01": [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "s1", "type": "function", "function": {"name": "run_sql", "arguments": json.dumps({"sql": "SELECT status FROM orders WHERE id = 1"})}},
                    {"id": "s2", "type": "function", "function": {"name": "run_sql", "arguments": json.dumps({"sql": "SELECT name FROM users WHERE id = 1"})}},
                ],
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "s3", "type": "function", "function": {"name": "run_sql", "arguments": json.dumps({"sql": "UPDATE orders SET status = 'live_verified_01' WHERE id = 1"})}},
                ],
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "s4", "type": "function", "function": {"name": "run_sql", "arguments": json.dumps({"sql": "SELECT status FROM orders WHERE id = 1"})}},
                    {"id": "s5", "type": "function", "function": {"name": "run_sql", "arguments": json.dumps({"sql": "SELECT name FROM users WHERE id = 1"})}},
                ],
            },
            {"role": "assistant", "content": "Order 1 updated and verified as live_verified_01."},
        ],
        "Live Resolved #1": [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "r1", "type": "function", "function": {"name": "get_issue", "arguments": json.dumps({"issue_id": 1})}},
                    {"id": "r2", "type": "function", "function": {"name": "get_issue", "arguments": json.dumps({"issue_id": 2})}},
                ],
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "r3", "type": "function", "function": {"name": "update_issue", "arguments": json.dumps({"issue_id": 1, "status": "closed", "title": "Live Resolved #1"})}},
                ],
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "r4", "type": "function", "function": {"name": "get_issue", "arguments": json.dumps({"issue_id": 1})}},
                    {"id": "r5", "type": "function", "function": {"name": "get_issue", "arguments": json.dumps({"issue_id": 2})}},
                ],
            },
            {"role": "assistant", "content": "Issue #1 closed with title Live Resolved #1."},
        ],
    }

    transport = _make_scripted_llm_transport(scripts)
    async with httpx.AsyncClient(transport=transport) as client:
        summary = await run_live_benchmark(
            model="mock-llm",
            api_base="https://mock.llm/v1",
            api_key="test-key",
            out_dir=tmp_path / "live_runs",
            per_domain=1,
            domains=("fs", "sqlite", "rest"),
            strategies=(CacheStrategy.NAIVE_TTL, CacheStrategy.DEPCACHE, CacheStrategy.DEPCACHE_ADAPTIVE),
            repetitions=1,
            rest_latency_ms=(0.0, 0.0),
            http_client=client,
        )

    assert summary["total_runs"] == 9
    # Naive-TTL serves stale reads on post-mutation verification across all 3 domains!
    assert summary["strategies"]["naive_ttl"]["stale_reads"] == 3
    # DepCache and DepCache-Adaptive achieve 0 stale reads and 100% independent end-state pass rate!
    assert summary["strategies"]["depcache"]["stale_reads"] == 0
    assert summary["strategies"]["depcache"]["end_state_pass_rate"] == 1.0
    assert summary["strategies"]["depcache"]["task_pass_rate"] == 1.0
    assert summary["strategies"]["depcache"]["hit_rate"] > 0.0
    assert summary["strategies"]["depcache_adaptive"]["stale_reads"] == 0
    assert summary["strategies"]["depcache_adaptive"]["task_pass_rate"] == 1.0

    # Verify JSONL & summary persistence
    run_dirs = list((tmp_path / "live_runs").glob("run_*"))
    assert len(run_dirs) == 1
    jsonl_lines = (run_dirs[0] / "live_tasks.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(jsonl_lines) == 9
    first_rec = json.loads(jsonl_lines[0])
    for key in (
        "task_id",
        "domain",
        "strategy",
        "test_date_utc",
        "model_requested",
        "model_resolved",
        "temperature",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "end_state_passed",
        "end_state_detail",
        "stale_reads",
        "tool_trace",
    ):
        assert key in first_rec


@pytest.mark.asyncio
async def test_live_end_state_grader_fails_when_llm_hallucinates_without_mutating(tmp_path: Path):
    """Independent disk/DB grader must fail if the LLM claims success without actually writing to disk."""
    task = build_live_eval_suite(per_domain=1, domains=("fs",))[0]
    transport = _make_scripted_llm_transport(
        {"LIVE_PATCH_01": [{"role": "assistant", "content": "Done! LIVE_PATCH_01 applied."}]}
    )
    async with httpx.AsyncClient(transport=transport) as client:
        rec = await run_live_agent_task(
            task,
            CacheStrategy.DEPCACHE,
            model="mock-hallucinator",
            api_base="https://mock.llm/v1",
            api_key="test-key",
            work_dir=tmp_path / "hallucinate",
            http_client=client,
        )

    assert rec["answer_passed"] is True
    assert rec["end_state_passed"] is False
    assert rec["task_passed"] is False


def test_resolve_api_key_matches_provider_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provider key selection must match --api-base or explicit --api-key-env even when multiple keys exist."""
    from bench.runner_live import _resolve_api_key

    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-openrouter-test")
    monkeypatch.setenv("GROQ_API_KEY", "sk-groq-test")
    monkeypatch.setenv("CUSTOM_KEY", "sk-custom-test")

    assert _resolve_api_key("https://openrouter.ai/api/v1") == ("sk-openrouter-test", "OPENROUTER_API_KEY")
    assert _resolve_api_key("https://api.openai.com/v1") == ("sk-openai-test", "OPENAI_API_KEY")
    assert _resolve_api_key("https://api.groq.com/openai/v1") == ("sk-groq-test", "GROQ_API_KEY")
    assert _resolve_api_key("https://openrouter.ai/api/v1", api_key_env="CUSTOM_KEY") == ("sk-custom-test", "CUSTOM_KEY")
