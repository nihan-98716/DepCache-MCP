"""60-task realistic multi-step MCP benchmark suite (20 Filesystem, 20 SQLite, 20 REST).

Each domain contains:
- 11 single-agent read-mutate-verify tasks (codebase/DB/issue exploration + patch + verification)
- 4 single-agent read-only exploration or write-at-end tasks (realistic non-stale-triggering mix)
- 5 two-agent shared-workspace tasks (Agent A & Agent B sharing the same MCP proxy)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ToolStep:
    """Single MCP tool call in a task trajectory."""

    tool: str
    arguments: dict[str, Any]
    agent: str = "agent_a"
    check_contains: str | None = None


@dataclass(frozen=True)
class BenchmarkTask:
    """Complete multi-step MCP agent benchmark task."""

    task_id: str
    domain: str  # "fs", "sqlite", "rest"
    mode: str  # "single_agent" or "two_agent"
    description: str
    steps: list[ToolStep]


def build_filesystem_tasks() -> list[BenchmarkTask]:
    """Build 20 realistic Filesystem MCP tasks on the 57-file Python repository."""
    tasks: list[BenchmarkTask] = []
    pkgs = ["services", "utils", "models"]

    # 11 single-agent read-mutate-verify tasks
    for idx in range(1, 12):
        pkg = pkgs[(idx - 1) % 3]
        mod_num = (idx - 1) % 10
        sibling_num = idx % 10
        target_file = f"src/{pkg}/mod_{mod_num}.py"
        sibling_file = f"src/{pkg}/mod_{sibling_num}.py"
        test_file = f"tests/test_mod_{mod_num}.py"
        marker = f"PATCHED_FIX_{idx}"

        steps = [
            ToolStep("list_dir", {"path": f"src/{pkg}"}),
            ToolStep("read_file", {"path": "src/config.py"}),
            ToolStep("read_file", {"path": target_file}),
            ToolStep("read_file", {"path": sibling_file}),
            ToolStep("read_file", {"path": test_file}),
            ToolStep("read_file", {"path": "src/config.py"}),
            ToolStep("read_file", {"path": sibling_file}),
            ToolStep("grep_search", {"path": f"src/{pkg}", "pattern": "def compute_"}),
            ToolStep(
                "write_file",
                {
                    "path": target_file,
                    "content": f'"""Patched {marker}."""\ndef compute_{mod_num}(x: int) -> int:\n    return x * {mod_num + 2}\n',
                },
            ),
            ToolStep("read_file", {"path": target_file}, check_contains=marker),
            ToolStep("grep_search", {"path": f"src/{pkg}", "pattern": marker}, check_contains=marker),
            ToolStep("read_file", {"path": "src/config.py"}),
            ToolStep("read_file", {"path": sibling_file}),
            ToolStep("read_file", {"path": test_file}),
        ]
        tasks.append(
            BenchmarkTask(
                task_id=f"fs_{idx:02d}",
                domain="fs",
                mode="single_agent",
                description=f"Explore {pkg}, patch {target_file}, verify update and untouched references.",
                steps=steps,
            )
        )

    # 4 single-agent read-only exploration (12-13) or write-at-end (14-15) tasks
    for idx in range(12, 16):
        pkg = pkgs[(idx - 1) % 3]
        mod_num = (idx - 1) % 10
        target_file = f"src/{pkg}/mod_{mod_num}.py"
        steps = [
            ToolStep("list_dir", {"path": f"src/{pkg}"}),
            ToolStep("read_file", {"path": "src/config.py"}),
            ToolStep("read_file", {"path": target_file}),
            ToolStep("grep_search", {"path": f"src/{pkg}", "pattern": "def compute_"}),
            ToolStep("read_file", {"path": "src/config.py"}, check_contains="DEFAULT_TIMEOUT"),
            ToolStep("read_file", {"path": target_file}, check_contains=f"compute_{mod_num}"),
            ToolStep("list_dir", {"path": f"src/{pkg}"}),
            ToolStep("read_file", {"path": "src/router.py"}, check_contains="ROUTES"),
            ToolStep("read_file", {"path": "src/router.py"}),
        ]
        if idx >= 14:
            # Write-at-end task (no post-write re-read of mutated file)
            steps.append(
                ToolStep("write_file", {"path": f"docs/notes_{idx}.md", "content": f"# Summary {idx}\n"})
            )
        tasks.append(
            BenchmarkTask(
                task_id=f"fs_{idx:02d}",
                domain="fs",
                mode="single_agent",
                description=f"Read-only exploration / summary task {idx} on {pkg}.",
                steps=steps,
            )
        )

    # 5 two-agent shared-workspace tasks
    for idx in range(16, 21):
        mod_num = (idx - 16) % 10
        new_file = f"src/utils/helper_{idx}.py"
        marker = f"SHARED_HELPER_{idx}"
        steps = [
            ToolStep("list_dir", {"path": "src/utils"}, agent="agent_a"),
            ToolStep("read_file", {"path": "src/auth.py"}, agent="agent_a"),
            ToolStep("read_file", {"path": "src/config.py"}, agent="agent_b"),
            ToolStep("read_file", {"path": "src/auth.py"}, agent="agent_b"),
            ToolStep("read_file", {"path": f"docs/guide_{mod_num % 5}.md"}, agent="agent_a"),
            ToolStep("read_file", {"path": f"docs/guide_{mod_num % 5}.md"}, agent="agent_b"),
            ToolStep("write_file", {"path": new_file, "content": f"TAG = '{marker}'\n"}, agent="agent_a"),
            ToolStep("list_dir", {"path": "src/utils"}, agent="agent_b", check_contains=f"helper_{idx}.py"),
            ToolStep("read_file", {"path": new_file}, agent="agent_b", check_contains=marker),
            ToolStep("read_file", {"path": "src/auth.py"}, agent="agent_b"),
            ToolStep("read_file", {"path": "src/config.py"}, agent="agent_a"),
            ToolStep("read_file", {"path": f"src/models/mod_{mod_num}.py"}, agent="agent_a"),
            ToolStep("read_file", {"path": f"src/models/mod_{mod_num}.py"}, agent="agent_b"),
        ]
        tasks.append(
            BenchmarkTask(
                task_id=f"fs_{idx:02d}",
                domain="fs",
                mode="two_agent",
                description=f"Two-agent shared repo workflow creating {new_file} with shared config/doc reads.",
                steps=steps,
            )
        )

    return tasks


def build_sqlite_tasks() -> list[BenchmarkTask]:
    """Build 20 realistic SQLite MCP tasks on the 5-table relational database."""
    tasks: list[BenchmarkTask] = []

    # 11 single-agent analytics + CRUD + verification tasks
    for idx in range(1, 12):
        order_id = idx
        user_id = ((idx - 1) % 20) + 1
        new_status = f"verified_{idx}"
        q_users = f"SELECT id, name, tier FROM users WHERE id = {user_id}"
        q_products = "SELECT id, sku, price FROM products WHERE id <= 5"
        q_join = f"SELECT u.name, o.status, o.total FROM users u JOIN orders o ON u.id = o.user_id WHERE o.id = {order_id}"

        steps = [
            ToolStep("list_tables", {}),
            ToolStep("run_sql", {"sql": q_users}),
            ToolStep("run_sql", {"sql": q_products}),
            ToolStep("run_sql", {"sql": q_join}),
            ToolStep("run_sql", {"sql": q_users}),
            ToolStep("run_sql", {"sql": q_products}),
            ToolStep("run_sql", {"sql": f"UPDATE orders SET status = '{new_status}' WHERE id = {order_id}"}),
            ToolStep("run_sql", {"sql": q_join}, check_contains=new_status),
            ToolStep("run_sql", {"sql": q_users}),
            ToolStep("run_sql", {"sql": q_products}),
            ToolStep("run_sql", {"sql": f"INSERT INTO audit_logs (entity, action) VALUES ('order_{order_id}', '{new_status}')"}),
            ToolStep("run_sql", {"sql": f"SELECT entity, action FROM audit_logs WHERE action = '{new_status}'"}, check_contains=new_status),
            ToolStep("run_sql", {"sql": q_users}),
            ToolStep("run_sql", {"sql": q_products}),
        ]
        tasks.append(
            BenchmarkTask(
                task_id=f"sql_{idx:02d}",
                domain="sqlite",
                mode="single_agent",
                description=f"Analytics + order {order_id} status update + audit log verification.",
                steps=steps,
            )
        )

    # 4 single-agent read-only reporting (12-13) or log-at-end (14-15) tasks
    for idx in range(12, 16):
        q_users = f"SELECT id, name, tier FROM users WHERE id <= {idx}"
        q_products = "SELECT id, sku, stock FROM products WHERE stock > 50"
        steps = [
            ToolStep("list_tables", {}),
            ToolStep("run_sql", {"sql": q_users}),
            ToolStep("run_sql", {"sql": q_products}),
            ToolStep("run_sql", {"sql": q_users}, check_contains="User_1"),
            ToolStep("run_sql", {"sql": q_products}, check_contains="SKU-001"),
            ToolStep("run_sql", {"sql": "SELECT COUNT(*) AS c FROM orders"}, check_contains="30"),
            ToolStep("run_sql", {"sql": "SELECT COUNT(*) AS c FROM orders"}),
        ]
        if idx >= 14:
            steps.append(
                ToolStep("run_sql", {"sql": f"INSERT INTO audit_logs (entity, action) VALUES ('report_{idx}', 'exported')"})
            )
        tasks.append(
            BenchmarkTask(
                task_id=f"sql_{idx:02d}",
                domain="sqlite",
                mode="single_agent",
                description=f"Read-only analytics / report export task {idx}.",
                steps=steps,
            )
        )

    # 5 two-agent concurrent-workspace SQLite tasks
    for idx in range(16, 21):
        prod_id = idx - 15
        new_stock = 900 + idx
        q_prod = f"SELECT id, sku, stock FROM products WHERE id = {prod_id}"
        q_users = "SELECT COUNT(*) AS total_users FROM users"
        q_orders = "SELECT id, status FROM orders WHERE id <= 5"

        steps = [
            ToolStep("run_sql", {"sql": q_users}, agent="agent_a"),
            ToolStep("run_sql", {"sql": q_prod}, agent="agent_a"),
            ToolStep("run_sql", {"sql": q_users}, agent="agent_b"),
            ToolStep("run_sql", {"sql": q_orders}, agent="agent_b"),
            ToolStep("run_sql", {"sql": q_prod}, agent="agent_b"),
            ToolStep("run_sql", {"sql": f"UPDATE products SET stock = {new_stock} WHERE id = {prod_id}"}, agent="agent_a"),
            ToolStep("run_sql", {"sql": q_prod}, agent="agent_b", check_contains=str(new_stock)),
            ToolStep("run_sql", {"sql": q_users}, agent="agent_b"),
            ToolStep("run_sql", {"sql": q_orders}, agent="agent_a"),
            ToolStep("run_sql", {"sql": q_orders}, agent="agent_b"),
            ToolStep("run_sql", {"sql": q_prod}, agent="agent_a", check_contains=str(new_stock)),
        ]
        tasks.append(
            BenchmarkTask(
                task_id=f"sql_{idx:02d}",
                domain="sqlite",
                mode="two_agent",
                description=f"Two-agent inventory update on product {prod_id} with shared users/orders queries.",
                steps=steps,
            )
        )

    return tasks


def build_rest_tasks() -> list[BenchmarkTask]:
    """Build 20 realistic REST Issue-Tracker MCP tasks."""
    tasks: list[BenchmarkTask] = []

    # 11 single-agent issue triage & update tasks
    for idx in range(1, 12):
        issue_id = idx
        sibling_id = (idx % 20) + 1
        if sibling_id == issue_id:
            sibling_id = 25
        new_title = f"Resolved Ticket #{idx}"

        steps = [
            ToolStep("list_issues", {"status": "open"}),
            ToolStep("get_issue", {"issue_id": issue_id}),
            ToolStep("get_issue", {"issue_id": sibling_id}),
            ToolStep("search_issues", {"query": f"Component {issue_id % 5}"}),
            ToolStep("get_issue", {"issue_id": sibling_id}),
            ToolStep("get_issue", {"issue_id": issue_id}),
            ToolStep("update_issue", {"issue_id": issue_id, "status": "closed", "title": new_title}),
            ToolStep("get_issue", {"issue_id": issue_id}, check_contains=new_title),
            ToolStep("list_issues", {"status": "closed"}, check_contains=new_title),
            ToolStep("get_issue", {"issue_id": sibling_id}),
            ToolStep("get_issue", {"issue_id": sibling_id}),
        ]
        tasks.append(
            BenchmarkTask(
                task_id=f"rest_{idx:02d}",
                domain="rest",
                mode="single_agent",
                description=f"Triage and close issue #{issue_id} while referencing sibling issue #{sibling_id}.",
                steps=steps,
            )
        )

    # 4 single-agent read-only triage (12-13) or create-at-end (14-15) tasks
    for idx in range(12, 16):
        ref_id = idx
        steps = [
            ToolStep("list_issues", {"status": "open"}),
            ToolStep("get_issue", {"issue_id": ref_id}),
            ToolStep("search_issues", {"query": f"Component {ref_id % 5}"}),
            ToolStep("get_issue", {"issue_id": ref_id}, check_contains=f"Issue #{ref_id}"),
            ToolStep("list_issues", {"status": "open"}, check_contains="Issue #1"),
            ToolStep("get_issue", {"issue_id": 1}),
            ToolStep("get_issue", {"issue_id": 1}),
        ]
        if idx >= 14:
            steps.append(
                ToolStep("create_issue", {"title": f"Follow-up Note #{idx}", "body": "Logged", "status": "open"})
            )
        tasks.append(
            BenchmarkTask(
                task_id=f"rest_{idx:02d}",
                domain="rest",
                mode="single_agent",
                description=f"Read-only issue triage / follow-up filing task {idx}.",
                steps=steps,
            )
        )

    # 5 two-agent shared issue-tracker tasks
    for idx in range(16, 21):
        ref_id = idx
        new_title = f"Escalated Bug #{idx}"
        steps = [
            ToolStep("list_issues", {"status": "open"}, agent="agent_a"),
            ToolStep("get_issue", {"issue_id": ref_id}, agent="agent_a"),
            ToolStep("get_issue", {"issue_id": ref_id}, agent="agent_b"),
            ToolStep("list_issues", {"status": "open"}, agent="agent_b"),
            ToolStep("create_issue", {"title": new_title, "body": "Auto-filed", "status": "open"}, agent="agent_a"),
            ToolStep("list_issues", {"status": "open"}, agent="agent_b", check_contains=new_title),
            ToolStep("get_issue", {"issue_id": ref_id}, agent="agent_b"),
            ToolStep("get_issue", {"issue_id": ref_id}, agent="agent_a"),
            ToolStep("list_issues", {"status": "open"}, agent="agent_a", check_contains=new_title),
        ]
        tasks.append(
            BenchmarkTask(
                task_id=f"rest_{idx:02d}",
                domain="rest",
                mode="two_agent",
                description=f"Two-agent triage creating '{new_title}' while referencing issue #{ref_id}.",
                steps=steps,
            )
        )

    return tasks


def load_all_60_tasks() -> list[BenchmarkTask]:
    """Return all 60 benchmark tasks (20 Filesystem, 20 SQLite, 20 REST)."""
    tasks = build_filesystem_tasks() + build_sqlite_tasks() + build_rest_tasks()
    assert len(tasks) == 60, f"Expected 60 tasks, got {len(tasks)}"
    return tasks
