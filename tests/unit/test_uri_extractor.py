"""Unit tests for typed Resource-URI extractors (Filesystem, SQLite, REST)."""

from pathlib import Path

from depcache_mcp.uri_extractor import ResourceURIExtractor, extract_sql_tables


def test_fs_path_canonicalization_eliminates_dotdot_and_relative(tmp_path: Path):
    src = tmp_path / "src"
    src.mkdir()
    target = src / "auth.py"
    target.write_text("x = 1\n")

    ext = ResourceURIExtractor(base_dir=tmp_path)
    r1 = ext.extract("read_file", {"path": "src/auth.py"})
    r2 = ext.extract("read_file", {"path": "./src/../src/auth.py"})
    r3 = ext.extract("read_file", {"path": str(target)})

    assert r1.exact_uris == r2.exact_uris == r3.exact_uris
    assert f"fs://{target.resolve().as_posix()}" in r1.exact_uris
    assert f"fs://{src.resolve().as_posix()}/" in r1.ancestor_uris
    assert f"fs://{tmp_path.resolve().as_posix()}/" in r1.ancestor_uris


def test_fs_symlink_canonicalization(tmp_path: Path):
    real_file = tmp_path / "real.py"
    real_file.write_text("print(1)\n")
    link_file = tmp_path / "alias.py"
    link_file.symlink_to(real_file)

    ext = ResourceURIExtractor(base_dir=tmp_path)
    r_real = ext.extract("read_file", {"path": "real.py"})
    r_link = ext.extract("read_file", {"path": "alias.py"})
    assert r_real.exact_uris == r_link.exact_uris


def test_fs_subtree_read_and_directory_mutate_flags(tmp_path: Path):
    ext = ResourceURIExtractor(base_dir=tmp_path)
    r_list = ext.extract("list_dir", {"path": "src"})
    r_grep = ext.extract("grep_search", {"dir": "src"})
    r_rm = ext.extract("rmdir", {"path": "src"})

    expected_dir = f"fs://{(tmp_path / 'src').resolve().as_posix()}/"
    assert f"subtree:{expected_dir}" in r_list.subtree_uris
    assert f"subtree:{expected_dir}" in r_grep.subtree_uris
    assert r_rm.is_directory_op is True


def test_sql_table_extraction_joins_subqueries_and_ctes():
    res_join = extract_sql_tables(
        "SELECT u.name, o.total FROM Users u JOIN Orders o ON u.id = o.user_id",
        db_name="shop",
    )
    assert res_join.exact_uris == {"sql://shop/users", "sql://shop/orders"}
    assert res_join.is_global is False

    res_cte = extract_sql_tables(
        "WITH recent AS (SELECT * FROM Invoices) SELECT * FROM recent WHERE total > 10",
        db_name="shop",
    )
    assert res_cte.exact_uris == {"sql://shop/invoices"}


def test_sql_unparseable_and_pragma_fallback_to_global():
    assert extract_sql_tables("PRAGMA table_info(users)", db_name="shop").is_global is True
    assert extract_sql_tables("NOT VALID SQL %%%", db_name="shop").is_global is True
    assert extract_sql_tables("", db_name="shop").is_global is True


def test_rest_endpoint_normalization_and_parent_collection():
    ext = ResourceURIExtractor()
    r1 = ext.extract("get_resource", {"endpoint": "https://api.local/issues/42/?verbose=1"})
    r2 = ext.extract("get_resource", {"endpoint": "/issues//42"})
    assert r1.exact_uris == r2.exact_uris == {"api://issues/42"}
    assert "api://issues/" in r1.ancestor_uris


def test_rest_tool_name_and_id_extraction():
    ext = ResourceURIExtractor()
    r_get = ext.extract("get_issue", {"issue_id": 42})
    r_list = ext.extract("list_issues", {})
    r_create = ext.extract("create_issue", {"title": "bug"})

    assert r_get.exact_uris == {"api://issues/42"}
    assert "api://issues/" in r_get.ancestor_uris
    assert "subtree:api://issues/" in r_list.subtree_uris
    assert r_create.exact_uris == {"api://issues/"}


def test_unrecognized_arguments_fallback_to_global():
    ext = ResourceURIExtractor()
    res = ext.extract("custom_action", {"foo": 123})
    assert res.is_global is True
