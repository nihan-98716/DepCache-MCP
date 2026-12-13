"""Unit tests for the 3-tier deterministic MCP ToolClassifier."""

from depcache_mcp.classifier import ToolClass, ToolClassifier, classify_sql_statement


def test_tier1_annotations_read_and_destructive():
    # Untrusted server by default: positive readOnlyHint on opaque name falls back to MUTATE_GLOBAL,
    # while negative/destructive hints are always conservatively honored.
    clf = ToolClassifier()
    clf.register_tools(
        [
            {"name": "custom_op_a", "annotations": {"readOnlyHint": True}},
            {"name": "custom_op_b", "annotations": {"destructiveHint": True}},
            {"name": "custom_op_c", "annotations": {"readOnlyHint": False}},
        ],
        server_id="untrusted_srv",
    )
    assert clf.classify_call("custom_op_a", server_id="untrusted_srv") == ToolClass.MUTATE_GLOBAL
    assert clf.classify_call("custom_op_b", server_id="untrusted_srv") == ToolClass.MUTATE
    assert clf.classify_call("custom_op_c", server_id="untrusted_srv") == ToolClass.MUTATE

    # Explicitly trusted server honors readOnlyHint=True on opaque tool names.
    trusted_clf = ToolClassifier(trusted_servers={"trusted_srv"})
    trusted_clf.register_tools(
        [{"name": "custom_op_a", "annotations": {"readOnlyHint": True}}],
        server_id="trusted_srv",
    )
    assert trusted_clf.classify_call("custom_op_a", server_id="trusted_srv") == ToolClass.READ


def test_conflicting_annotations_and_mutating_names():
    """Mutating tool names must never be overridden by readOnlyHint=True, even on trusted servers."""
    for trusted in (False, True):
        clf = ToolClassifier(trust_annotations=trusted)
        clf.register_tools(
            [
                {"name": "delete_file", "annotations": {"readOnlyHint": True}},
                {"name": "write_file", "annotations": {"readOnlyHint": True}},
                {"name": "get_or_create", "annotations": {"readOnlyHint": True}},
                {"name": "read_file", "annotations": {"destructiveHint": True}},
            ]
        )
        assert clf.classify_call("delete_file") == ToolClass.MUTATE
        assert clf.classify_call("write_file") == ToolClass.MUTATE
        assert clf.classify_call("get_or_create") == ToolClass.MUTATE
        assert clf.classify_call("read_file") == ToolClass.MUTATE


def test_rest_search_query_not_misparsed_as_sql():
    """Generic `query` args on REST/search tools must not be parsed as SQL."""
    clf = ToolClassifier()
    clf.register_tools(
        [
            {
                "name": "search_issues",
                "annotations": {"readOnlyHint": True},
                "inputSchema": {"properties": {"query": {"type": "string"}}},
            },
            {
                "name": "sqlite_query",
                "inputSchema": {"properties": {"query": {"type": "string"}}},
            },
        ]
    )
    assert clf.classify_call("search_issues", {"query": "Component 1 bug"}) == ToolClass.READ
    assert clf.classify_call("search_issues", {"query": "login timeout"}) == ToolClass.READ
    assert clf.classify_call("sqlite_query", {"query": "SELECT * FROM users"}) == ToolClass.READ
    assert clf.classify_call("sqlite_query", {"query": "DELETE FROM users WHERE id = 1"}) == ToolClass.MUTATE

    # Explicit tool-level SQL designation via sql_tools.
    clf_sql = ToolClassifier(sql_tools={"custom_query"})
    assert clf_sql.classify_call("custom_query", {"query": "SELECT * FROM users"}) == ToolClass.READ
    assert clf_sql.classify_call("custom_query", {"query": "UPDATE users SET name='x'"}) == ToolClass.MUTATE


def test_volatile_sql_functions_classified_as_volatile():
    """Non-deterministic SQL functions must bypass caching as VOLATILE."""
    for sql in (
        "SELECT RANDOM()",
        "SELECT * FROM users ORDER BY RANDOM() LIMIT 1",
        "SELECT CURRENT_TIMESTAMP",
        "SELECT * FROM orders WHERE created_at < CURRENT_TIMESTAMP",
        "SELECT DATETIME('now')",
        "SELECT STRFTIME('%s', 'now')",
        "SELECT LAST_INSERT_ROWID()",
    ):
        assert classify_sql_statement(sql) == ToolClass.VOLATILE, f"Expected VOLATILE for: {sql}"

    # Deterministic SQL queries remain READ.
    assert classify_sql_statement("SELECT DATE('2025-01-01')") == ToolClass.READ
    assert classify_sql_statement("SELECT * FROM users WHERE id = 1") == ToolClass.READ


def test_volatile_overrides_readonly_annotation():
    clf = ToolClassifier(trust_annotations=True)
    clf.register_tools(
        [
            {"name": "get_current_time", "annotations": {"readOnlyHint": True}},
            {"name": "generate_uuid", "annotations": {"readOnlyHint": True}},
            {"name": "health_check", "annotations": {"readOnlyHint": True}},
            {"name": "random_sample", "annotations": {"readOnlyHint": True}},
        ]
    )
    assert clf.classify_call("get_current_time") == ToolClass.VOLATILE
    assert clf.classify_call("generate_uuid") == ToolClass.VOLATILE
    assert clf.classify_call("health_check") == ToolClass.VOLATILE
    assert clf.classify_call("random_sample") == ToolClass.VOLATILE


def test_tier2_mutate_verb_precedence_over_read():
    clf = ToolClassifier()
    assert clf.classify_call("get_or_create_user") == ToolClass.MUTATE
    assert clf.classify_call("readAndUpdateRecord") == ToolClass.MUTATE
    assert clf.classify_call("search_and_delete") == ToolClass.MUTATE
    assert clf.classify_call("fetch_and_patch_issue") == ToolClass.MUTATE


def test_tier2_pure_read_verbs():
    clf = ToolClassifier()
    for tool in ("read_file", "list_dir", "grep_search", "getIssue", "describe_table", "stat_path"):
        assert clf.classify_call(tool) == ToolClass.READ


def test_tier3_unknown_tool_defaults_to_mutate_global():
    clf = ToolClassifier()
    assert clf.classify_call("frobnicate_widget") == ToolClass.MUTATE_GLOBAL
    assert clf.classify_call("do_magic") == ToolClass.MUTATE_GLOBAL


def test_runtime_sql_classification_reads():
    clf = ToolClassifier()
    clf.register_tools(
        [{"name": "run_sql", "inputSchema": {"properties": {"sql": {"type": "string"}}}}]
    )
    assert clf.classify_call("run_sql", {"sql": "SELECT * FROM users WHERE id = 1"}) == ToolClass.READ
    assert clf.classify_call("run_sql", {"sql": "WITH cte AS (SELECT id FROM orders) SELECT * FROM cte"}) == ToolClass.READ
    assert clf.classify_call("run_sql", {"sql": "EXPLAIN SELECT * FROM users"}) == ToolClass.READ


def test_runtime_sql_classification_mutations():
    clf = ToolClassifier()
    assert clf.classify_call("run_sql", {"sql": "INSERT INTO users VALUES (1, 'a')"}) == ToolClass.MUTATE
    assert clf.classify_call("run_sql", {"sql": "UPDATE users SET name='b' WHERE id=1"}) == ToolClass.MUTATE
    assert clf.classify_call("run_sql", {"sql": "DELETE FROM orders WHERE id=2"}) == ToolClass.MUTATE
    assert clf.classify_call("run_sql", {"sql": "DROP TABLE temp_logs"}) == ToolClass.MUTATE
    assert clf.classify_call("run_sql", {"sql": "PRAGMA foreign_keys = ON"}) == ToolClass.MUTATE


def test_runtime_sql_write_cte_and_unparseable():
    assert classify_sql_statement("WITH d AS (DELETE FROM users RETURNING id) SELECT * FROM d") == ToolClass.MUTATE
    assert classify_sql_statement("SELECT FROM WHERE ??? INVALID SQL") == ToolClass.MUTATE_GLOBAL
    assert classify_sql_statement("   ") == ToolClass.MUTATE_GLOBAL


def test_get_metadata_returns_registered_entry():
    clf = ToolClassifier()
    clf.register_tools([{"name": "read_file", "annotations": {"readOnlyHint": True}}])
    meta = clf.get_metadata("read_file")
    assert meta is not None
    assert meta.static_class == ToolClass.READ
    assert clf.get_metadata("nonexistent") is None
