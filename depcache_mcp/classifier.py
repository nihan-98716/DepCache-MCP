"""3-tier deterministic READ / MUTATE / MUTATE_GLOBAL / VOLATILE classifier for MCP tools."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from typing import Any

import sqlglot
from sqlglot import exp


class ToolClass(str, Enum):
    """Classification categories for MCP tool invocations."""

    READ = "READ"
    MUTATE = "MUTATE"
    MUTATE_GLOBAL = "MUTATE_GLOBAL"
    VOLATILE = "VOLATILE"


VOLATILE_TOKENS: frozenset[str] = frozenset(
    {
        "time",
        "timestamp",
        "now",
        "clock",
        "date",
        "uuid",
        "guid",
        "random",
        "rand",
        "nonce",
        "health",
        "healthcheck",
        "ping",
        "uptime",
        "metrics",
    }
)

GENERIC_EXEC_VERBS: frozenset[str] = frozenset({"run", "exec", "execute"})

MUTATE_VERBS: frozenset[str] = frozenset(
    {
        "write",
        "edit",
        "create",
        "delete",
        "del",
        "remove",
        "rm",
        "rmdir",
        "unlink",
        "update",
        "insert",
        "upsert",
        "drop",
        "alter",
        "truncate",
        "patch",
        "put",
        "post",
        "rename",
        "move",
        "mv",
        "copy",
        "cp",
        "mkdir",
        "chmod",
        "chown",
        "exec",
        "execute",
        "run",
        "apply",
        "commit",
        "push",
        "merge",
        "close",
        "reopen",
        "assign",
        "set",
        "clear",
        "reset",
        "purge",
        "append",
        "replace",
        "add",
        "comment",
        "label",
    }
)

READ_VERBS: frozenset[str] = frozenset(
    {
        "get",
        "read",
        "list",
        "ls",
        "search",
        "find",
        "grep",
        "glob",
        "query",
        "select",
        "stat",
        "info",
        "describe",
        "show",
        "fetch",
        "view",
        "inspect",
        "head",
        "tail",
        "count",
        "exists",
        "check",
        "diff",
        "cat",
        "tree",
        "schema",
    }
)

# Explicit SQL argument keys always indicate SQL payloads.
EXPLICIT_SQL_ARG_KEYS: frozenset[str] = frozenset({"sql", "statement", "sql_query"})

# Generic "query" is only treated as SQL when the tool itself is designated as a SQL tool.
AMBIGUOUS_SQL_ARG_KEYS: frozenset[str] = frozenset({"query"})

# Backward-compatible union for callers inspecting known SQL parameter names.
SQL_ARG_KEYS: frozenset[str] = EXPLICIT_SQL_ARG_KEYS | AMBIGUOUS_SQL_ARG_KEYS

SQL_TOOL_NAME_TOKENS: frozenset[str] = frozenset(
    {"sql", "sqlite", "postgres", "postgresql", "mysql", "mariadb", "duckdb", "db", "database"}
)

_SQL_WRITE_EXPRESSIONS = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Create,
    exp.Drop,
    exp.Alter,
    exp.Merge,
    exp.Command,
    exp.Pragma,
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
)

_SQL_WRITE_REGEX = re.compile(
    r"\b(INSERT|UPDATE|DELETE|REPLACE|CREATE|DROP|ALTER|TRUNCATE|ATTACH|DETACH|VACUUM|REINDEX|PRAGMA)\b",
    re.IGNORECASE,
)

# Non-deterministic SQL functions/keywords whose outputs must never be cached.
_SQL_VOLATILE_REGEX = re.compile(
    r"\b("
    r"RANDOM|RANDOMBLOB|CURRENT_TIMESTAMP|CURRENT_DATE|CURRENT_TIME|"
    r"NOW|UUID|GEN_RANDOM_UUID|NEWID|LAST_INSERT_ROWID|CHANGES|TOTAL_CHANGES"
    r")\b"
    r"|"
    r"\b(DATETIME|DATE|TIME|JULIANDAY|STRFTIME|UNIXEPOCH)\s*\(\s*(\)|[^)]*['\"]now['\"])",
    re.IGNORECASE,
)

_SQL_EXPLAIN_PREFIX = re.compile(r"^\s*EXPLAIN\s+(?:QUERY\s+PLAN\s+)?", re.IGNORECASE)
_SQL_FAST_SELECT_PREFIX = re.compile(
    r"^SELECT\s+(?!FROM\b).+\bFROM\s+[A-Za-z_`\"\[]", re.IGNORECASE | re.DOTALL
)
_SQL_SAFE_CHARS = re.compile(r"^[A-Za-z0-9_.*,\s=<>!()'\"+\-/%:`\[\]]+$")
_SQL_EXTRA_UNSAFE = re.compile(
    r"\b(INTO|BEGIN|COMMIT|ROLLBACK|SAVEPOINT|RELEASE|ANALYZE)\b", re.IGNORECASE
)


def _tokenize_name(name: str) -> list[str]:
    """Split snake_case, kebab-case, dot.case, and camelCase tool names into lowercase tokens."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return [tok.lower() for tok in re.split(r"[^a-zA-Z0-9]+", spaced) if tok]


def extract_sql_argument(
    tool_name: str,
    arguments: dict[str, Any] | None,
    *,
    is_sql_tool: bool = False,
    sql_tools: frozenset[str] | set[str] | None = None,
) -> str | None:
    """Return the SQL string argument if and only if the invocation carries a SQL payload.

    Explicit SQL keys (`sql`, `statement`, `sql_query`) are always treated as SQL.
    The generic `query` key is only treated as SQL when the tool is explicitly designated
    as a SQL tool (via `is_sql_tool`, `sql_tools`, or SQL-specific tool-name tokens), so
    non-SQL search tools such as `search_issues(query="...")` are never misparsed as SQL.
    """
    if not arguments:
        return None

    for key, value in arguments.items():
        if key.lower() in EXPLICIT_SQL_ARG_KEYS and isinstance(value, str):
            return value

    tool_is_sql = (
        is_sql_tool
        or (sql_tools is not None and tool_name in sql_tools)
        or bool(set(_tokenize_name(tool_name)) & SQL_TOOL_NAME_TOKENS)
    )
    if tool_is_sql:
        for key, value in arguments.items():
            if key.lower() in AMBIGUOUS_SQL_ARG_KEYS and isinstance(value, str):
                return value

    return None


@lru_cache(maxsize=4096)
def classify_sql_statement(sql: str) -> ToolClass:
    """Classify a SQL string as READ, MUTATE, MUTATE_GLOBAL, or VOLATILE."""
    stripped = sql.strip()
    if not stripped:
        return ToolClass.MUTATE_GLOBAL

    # Unwrap SQLite EXPLAIN / EXPLAIN QUERY PLAN so inner SELECT vs DML is classified accurately.
    explain_match = _SQL_EXPLAIN_PREFIX.match(stripped)
    if explain_match:
        inner = stripped[explain_match.end() :].strip()
        return classify_sql_statement(inner)

    # Conservative regex pre-check catches write CTEs, PRAGMAs, and dialect-specific DDL.
    if _SQL_WRITE_REGEX.search(stripped):
        try:
            statements = sqlglot.parse(stripped, read="sqlite")
            if not statements or any(s is None for s in statements):
                return ToolClass.MUTATE_GLOBAL
            return ToolClass.MUTATE
        except Exception:
            return ToolClass.MUTATE_GLOBAL

    # Detect non-deterministic SQL functions/keywords (RANDOM(), CURRENT_TIMESTAMP, etc.).
    if _SQL_VOLATILE_REGEX.search(stripped):
        return ToolClass.VOLATILE

    # Sound fast-path for clean single-statement deterministic SELECT queries (~0.25 ms saved).
    candidate = stripped[:-1].rstrip() if stripped.endswith(";") else stripped
    if (
        ";" not in candidate
        and "--" not in candidate
        and "/*" not in candidate
        and _SQL_FAST_SELECT_PREFIX.match(candidate)
        and _SQL_SAFE_CHARS.match(candidate)
        and not _SQL_EXTRA_UNSAFE.search(candidate)
    ):
        return ToolClass.READ

    try:
        statements = sqlglot.parse(stripped, read="sqlite")
    except Exception:
        return ToolClass.MUTATE_GLOBAL

    if not statements or any(s is None for s in statements):
        return ToolClass.MUTATE_GLOBAL

    for stmt in statements:
        if isinstance(stmt, _SQL_WRITE_EXPRESSIONS):
            return ToolClass.MUTATE
        if any(stmt.find(expr_type) is not None for expr_type in _SQL_WRITE_EXPRESSIONS):
            return ToolClass.MUTATE
        if not isinstance(stmt, (exp.Select, exp.Union, exp.Subquery)):
            return ToolClass.MUTATE

    return ToolClass.READ


@dataclass(frozen=True)
class ToolMetadata:
    """Normalized metadata for a registered MCP tool."""

    name: str
    static_class: ToolClass
    is_sql_tool: bool
    annotations: dict[str, Any]
    server_id: str | None = None

    @property
    def has_sql_param(self) -> bool:
        """Backward-compatible alias for `is_sql_tool`."""
        return self.is_sql_tool


class ToolClassifier:
    """3-tier deterministic MCP tool classifier with conservative mutation precedence.

    Precedence (non-SQL tools):
      1. Conservative mutating annotations (`destructiveHint=True` or `readOnlyHint=False`) -> MUTATE
      2. Mutating verb tokens (`MUTATE_VERBS`) -> MUTATE (overrides volatile tokens, read verbs, and untrusted `readOnlyHint=True`)
      3. Volatile denylist (`VOLATILE_TOKENS`) -> VOLATILE
      4. Read verb tokens (`READ_VERBS`) -> READ
      5. Positive `readOnlyHint=True` ONLY when `trust_annotations=True` or server is in `trusted_servers`
      6. Safe-by-default fallback -> MUTATE_GLOBAL
    For SQL tools, the SQL statement is classified before tool-name volatility so DML/DDL remains MUTATE.
    """

    def __init__(
        self,
        *,
        trust_annotations: bool = False,
        trusted_servers: set[str] | frozenset[str] | None = None,
        sql_tools: set[str] | frozenset[str] | None = None,
    ) -> None:
        self._registry: dict[tuple[str | None, str], ToolMetadata] = {}
        self.trust_annotations = trust_annotations
        self.trusted_servers: set[str] = set(trusted_servers or ())
        self.sql_tools: set[str] = set(sql_tools or ())

    def _is_trusted(self, server_id: str | None) -> bool:
        if self.trust_annotations:
            return True
        return server_id is not None and server_id in self.trusted_servers

    def register_tools(
        self,
        tools: list[dict[str, Any]],
        *,
        server_id: str | None = None,
    ) -> None:
        """Register tool definitions intercepted from an MCP tools/list response."""
        trusted = self._is_trusted(server_id)
        for tool in tools:
            name = str(tool.get("name", "")).strip()
            if not name:
                continue
            annotations = tool.get("annotations") or {}
            input_schema = tool.get("inputSchema") or {}
            props = input_schema.get("properties") or {}
            tokens = set(_tokenize_name(name))
            is_sql_tool = (
                name in self.sql_tools
                or any(k.lower() in EXPLICIT_SQL_ARG_KEYS for k in props)
                or bool(tokens & SQL_TOOL_NAME_TOKENS)
            )
            static_class = self._classify_static(name, annotations, trust_read_only_hint=trusted)
            self._registry[(server_id, name)] = ToolMetadata(
                name=name,
                static_class=static_class,
                is_sql_tool=is_sql_tool,
                annotations=dict(annotations),
                server_id=server_id,
            )

    def _classify_static(
        self,
        name: str,
        annotations: dict[str, Any],
        *,
        trust_read_only_hint: bool = False,
    ) -> ToolClass:
        tokens = set(_tokenize_name(name))

        # 1. Conservative negative/destructive MCP annotations always force MUTATE.
        if annotations.get("destructiveHint") is True:
            return ToolClass.MUTATE
        if annotations.get("readOnlyHint") is False:
            return ToolClass.MUTATE

        # 2. Mutating verbs strictly override volatile tokens, read verbs, and untrusted readOnlyHint=True.
        if tokens & MUTATE_VERBS:
            return ToolClass.MUTATE

        # 3. Volatile denylist for non-mutating tools.
        if tokens & VOLATILE_TOKENS:
            return ToolClass.VOLATILE

        # 4. Read verbs.
        if tokens & READ_VERBS:
            return ToolClass.READ

        # 5. Positive readOnlyHint=True is honored only for explicitly trusted servers.
        if trust_read_only_hint and annotations.get("readOnlyHint") is True:
            return ToolClass.READ

        # 6. Safe-by-default fallback.
        return ToolClass.MUTATE_GLOBAL

    def classify_call(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        server_id: str | None = None,
    ) -> ToolClass:
        """Classify a specific tools/call invocation using static metadata + runtime SQL check."""
        args = arguments or {}
        meta = self._registry.get((server_id, tool_name))

        if meta is None:
            static_cls = self._classify_static(
                tool_name, {}, trust_read_only_hint=self._is_trusted(server_id)
            )
            is_sql = False
        else:
            static_cls = meta.static_class
            is_sql = meta.is_sql_tool

        # Never downgrade an explicit mutation annotation or specific mutating verb via SQL parsing
        # (generic SQL executors like run_sql/execute_sql delegate to SQL AST inspection unless annotated mutating).
        annotations = meta.annotations if meta is not None else {}
        has_explicit_mutate_hint = (
            annotations.get("destructiveHint") is True
            or annotations.get("readOnlyHint") is False
        )
        has_specific_mutate_verb = bool(set(_tokenize_name(tool_name)) & (MUTATE_VERBS - GENERIC_EXEC_VERBS))
        if has_explicit_mutate_hint or has_specific_mutate_verb:
            return ToolClass.MUTATE

        # Classify SQL statements BEFORE tool-name volatility so SQL DML/DDL stays MUTATE.
        sql_text = extract_sql_argument(
            tool_name, args, is_sql_tool=is_sql, sql_tools=self.sql_tools
        )
        if sql_text is not None:
            return classify_sql_statement(sql_text)

        return static_cls

    def get_metadata(self, tool_name: str, *, server_id: str | None = None) -> ToolMetadata | None:
        """Return registered metadata for a (server_id, tool_name) pair, if available."""
        return self._registry.get((server_id, tool_name))
