"""Typed Resource-URI extractors for Filesystem (fs://), SQLite (sql://), and REST (api://)."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp

from depcache_mcp.classifier import _tokenize_name, extract_sql_argument

FS_PATH_KEYS: frozenset[str] = frozenset(
    {
        "path",
        "file_path",
        "filepath",
        "filename",
        "file",
        "dir",
        "directory",
        "root",
        "src",
        "dst",
        "source",
        "destination",
        "target",
        "old_path",
        "new_path",
    }
)

FS_SUBTREE_READ_VERBS: frozenset[str] = frozenset(
    {"list", "ls", "grep", "search", "find", "glob", "tree"}
)

FS_ALWAYS_DIR_MUTATE_VERBS: frozenset[str] = frozenset({"rmdir", "rmtree"})
FS_MAYBE_DIR_MUTATE_VERBS: frozenset[str] = frozenset({"rename", "move", "mv", "delete", "remove", "rm", "copy", "cp"})
FS_DIRECTORY_MUTATE_VERBS: frozenset[str] = FS_ALWAYS_DIR_MUTATE_VERBS | FS_MAYBE_DIR_MUTATE_VERBS

SQL_SCHEMA_TOOL_TOKENS: frozenset[str] = frozenset({"tables", "table", "schema"})
SQL_CATALOG_TABLES: frozenset[str] = frozenset(
    {"sqlite_master", "sqlite_schema", "sqlite_temp_master", "sqlite_temp_schema", "information_schema"}
)

REST_ENDPOINT_KEYS: frozenset[str] = frozenset({"endpoint", "route", "url", "resource_path"})
REST_COLLECTION_KEYS: frozenset[str] = frozenset({"collection", "resource", "entity"})
REST_ID_KEYS: frozenset[str] = frozenset({"id", "issue_id", "ticket_id", "item_id", "record_id"})


@dataclass
class URIExtractionResult:
    """Canonical resource dependencies extracted from an MCP tool invocation."""

    exact_uris: set[str] = field(default_factory=set)
    ancestor_uris: set[str] = field(default_factory=set)
    subtree_uris: set[str] = field(default_factory=set)
    is_global: bool = False
    is_directory_op: bool = False

    def all_epoch_uris(self) -> set[str]:
        """Return all URIs whose epoch counters participate in coherence checks."""
        return self.exact_uris | self.ancestor_uris | self.subtree_uris


def _normalize_fs_path_str(raw_path: str, base_dir_str: str | None = None) -> str:
    """Resolve relative paths, '..' segments, and symlinks to a canonical POSIX path string."""
    joined = (
        raw_path
        if os.path.isabs(raw_path) or base_dir_str is None
        else os.path.join(base_dir_str, raw_path)
    )
    return os.path.realpath(joined)


def _fs_uri_str(resolved: str, is_dir: bool = False) -> str:
    if is_dir and not resolved.endswith("/"):
        return f"fs://{resolved}/"
    return f"fs://{resolved}"


def _fs_ancestors_str(resolved: str, boundary_str: str | None = None) -> set[str]:
    """Return canonical directory ancestor URIs up to boundary_str (inclusive) via fast string slicing."""
    ancestors: set[str] = set()
    cur = resolved
    while True:
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        ancestors.add(f"fs://{parent}/" if not parent.endswith("/") else f"fs://{parent}")
        if boundary_str is not None and parent == boundary_str:
            break
        cur = parent
    return ancestors


@lru_cache(maxsize=4096)
def _parse_sql_table_names(stripped: str) -> tuple[frozenset[str], bool, bool]:
    """Memoized SQL AST table-name extractor returning (table_names, is_global, touches_schema)."""
    try:
        statements = sqlglot.parse(stripped, read="sqlite")
    except Exception:
        return frozenset(), True, True

    if not statements or any(s is None for s in statements):
        return frozenset(), True, True

    tables: set[str] = set()
    touches_schema = False
    for stmt in statements:
        if isinstance(stmt, (exp.Pragma, exp.Command)):
            return frozenset(), True, True

        if isinstance(stmt, (exp.Create, exp.Drop, exp.Alter)):
            touches_schema = True

        cte_names: set[str] = set()
        for cte in stmt.find_all(exp.CTE):
            alias = cte.alias
            if alias:
                cte_names.add(alias.lower())

        for tbl in stmt.find_all(exp.Table):
            tbl_name = (tbl.name or "").strip()
            if not tbl_name:
                continue
            normalized = tbl_name.lower()
            if normalized in cte_names:
                continue
            if normalized in SQL_CATALOG_TABLES:
                touches_schema = True
                continue
            tables.add(normalized)

    if not tables and not touches_schema:
        return frozenset(), True, False
    return frozenset(tables), False, touches_schema


def extract_sql_tables(sql: str, db_name: str = "default") -> URIExtractionResult:
    """Extract canonical sql://db/table (and sql://db/__schema__) URIs via memoized sqlglot AST."""
    result = URIExtractionResult()
    stripped = sql.strip()
    if not stripped:
        result.is_global = True
        return result

    table_names, is_global, touches_schema = _parse_sql_table_names(stripped)
    if is_global:
        result.is_global = True
        return result

    result.exact_uris = {f"sql://{db_name}/{t}" for t in table_names}
    if touches_schema:
        result.exact_uris.add(f"sql://{db_name}/__schema__")
    return result


def _normalize_rest_endpoint(raw: str) -> str:
    """Normalize REST path (strip scheme/host, query params, duplicate/trailing slashes)."""
    cleaned = re.sub(r"^https?://[^/]+", "", raw.strip())
    cleaned = cleaned.split("?", 1)[0].split("#", 1)[0]
    cleaned = re.sub(r"/{2,}", "/", cleaned).strip("/")
    return cleaned.lower()


class ResourceURIExtractor:
    """Extracts typed Resource URIs across Filesystem, SQLite, and REST MCP servers."""

    def __init__(
        self,
        base_dir: str | Path | None = None,
        default_db: str = "default",
        sql_tools: set[str] | frozenset[str] | None = None,
    ) -> None:
        self.base_dir = Path(base_dir).resolve(strict=False) if base_dir is not None else None
        self._base_dir_str: str | None = str(self.base_dir) if self.base_dir is not None else None
        self.default_db = default_db
        self.sql_tools: set[str] = set(sql_tools or ())

    def extract(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        server_id: str = "default",
    ) -> URIExtractionResult:
        """Extract exact, ancestor, and subtree Resource URIs for a tool call."""
        args = arguments or {}
        tokens = set(_tokenize_name(tool_name))

        # 1. SQLite / SQL extraction (explicit SQL arg or designated SQL tool only)
        sql_text = extract_sql_argument(tool_name, args, sql_tools=self.sql_tools)
        if sql_text is not None:
            db_name = str(args.get("db") or args.get("database") or server_id or self.default_db)
            return extract_sql_tables(sql_text, db_name=db_name)

        # 1b. SQL schema metadata tools (e.g., list_tables(), describe_table(table="users"))
        if tokens & SQL_SCHEMA_TOOL_TOKENS and tokens & {"list", "describe", "show", "get", "inspect"}:
            db_name = str(args.get("db") or args.get("database") or server_id or self.default_db)
            res = URIExtractionResult()
            res.exact_uris.add(f"sql://{db_name}/__schema__")
            tbl = args.get("table") or args.get("table_name")
            if isinstance(tbl, str) and tbl.strip():
                res.exact_uris.add(f"sql://{db_name}/{tbl.strip().lower()}")
            return res

        # 2. Filesystem extraction
        fs_paths: list[str] = []
        for key, value in args.items():
            if key.lower() in FS_PATH_KEYS and isinstance(value, str) and value.strip():
                fs_paths.append(value.strip())

        if fs_paths:
            res = URIExtractionResult()
            is_subtree_read = bool(tokens & FS_SUBTREE_READ_VERBS)
            is_explicit_file_op = "file" in tokens
            is_dir_verb = bool(tokens & FS_ALWAYS_DIR_MUTATE_VERBS) or (
                bool(tokens & FS_MAYBE_DIR_MUTATE_VERBS) and not is_explicit_file_op
            )
            is_dir_op = is_dir_verb

            for raw_p in fs_paths:
                resolved = _normalize_fs_path_str(raw_p, self._base_dir_str)
                if (not is_subtree_read) and bool(tokens & FS_DIRECTORY_MUTATE_VERBS) and (raw_p.endswith("/") or os.path.isdir(resolved)):
                    is_dir_op = True
                if is_subtree_read:
                    dir_uri = _fs_uri_str(resolved, is_dir=True)
                    res.subtree_uris.add(f"subtree:{dir_uri}")
                    res.exact_uris.add(dir_uri)
                else:
                    res.exact_uris.add(_fs_uri_str(resolved, is_dir=False))
                res.ancestor_uris.update(_fs_ancestors_str(resolved, self._base_dir_str))
            res.is_directory_op = is_dir_op
            return res

        # 3. REST / Issue-Tracker extraction
        rest_res = self._extract_rest(tool_name, tokens, args, server_id=server_id)
        if rest_res is not None:
            return rest_res

        # 4. Fallback: no recognizable resource URI -> conservative global scope
        return URIExtractionResult(is_global=True)

    def _extract_rest(
        self,
        tool_name: str,
        tokens: set[str],
        args: dict[str, Any],
        *,
        server_id: str = "default",
    ) -> URIExtractionResult | None:
        srv_prefix = "" if server_id == "default" else f"{server_id}/"
        non_bulk_tokens = {"list", "search", "find", "query", "get", "read", "create", "add", "post", "new"}

        # Case A: explicit endpoint / route / url parameter
        for key, value in args.items():
            if key.lower() in REST_ENDPOINT_KEYS and isinstance(value, str) and value.strip():
                norm = _normalize_rest_endpoint(value)
                if not norm:
                    return URIExtractionResult(is_global=True)
                parts = norm.split("/")
                res = URIExtractionResult()
                is_list_op = bool(tokens & {"list", "search", "find", "query"})
                if is_list_op or len(parts) == 1:
                    col_uri = f"api://{srv_prefix}{norm}/"
                    res.exact_uris.add(col_uri)
                    if is_list_op:
                        res.subtree_uris.add(f"subtree:{col_uri}")
                    elif not (tokens & non_bulk_tokens):
                        res.is_directory_op = True
                else:
                    res.exact_uris.add(f"api://{srv_prefix}{norm}")
                    for i in range(1, len(parts)):
                        parent_col = "/".join(parts[:i])
                        res.ancestor_uris.add(f"api://{srv_prefix}{parent_col}/")
                return res

        # Case B: collection/entity + optional id (e.g., get_issue(issue_id=42), search_issues(query=...))
        collection: str | None = None
        for key, value in args.items():
            if key.lower() in REST_COLLECTION_KEYS and isinstance(value, str) and value.strip():
                collection = value.strip().lower().strip("/")
                break

        item_id: str | None = None
        for key, value in args.items():
            if key.lower() in REST_ID_KEYS and value is not None and str(value).strip():
                item_id = str(value).strip().lower()
                if collection is None and key.lower().endswith("_id"):
                    prefix = key.lower()[:-3]
                    if prefix:
                        collection = prefix + "s" if not prefix.endswith("s") else prefix
                break

        # Infer collection from tool name (e.g. list_issues, search_issues, create_ticket, update_issue)
        if collection is None:
            for noun in ("issues", "issue", "tickets", "ticket", "users", "user", "comments", "comment"):
                if noun in tokens:
                    collection = noun if noun.endswith("s") else noun + "s"
                    break

        if collection is not None:
            res = URIExtractionResult()
            col_uri = f"api://{srv_prefix}{collection}/"
            if item_id is not None:
                res.exact_uris.add(f"api://{srv_prefix}{collection}/{item_id}")
                res.ancestor_uris.add(col_uri)
            else:
                res.exact_uris.add(col_uri)
                if tokens & {"list", "search", "find", "query", "get"}:
                    res.subtree_uris.add(f"subtree:{col_uri}")
                elif not (tokens & non_bulk_tokens):
                    # Collection-wide / bulk mutation invalidates all cached items in the collection subtree.
                    res.is_directory_op = True
            return res

        return None
