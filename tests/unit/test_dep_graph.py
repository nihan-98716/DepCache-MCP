"""Unit tests for DependencyGraph surgical, hierarchical, and wildcard-global invalidation."""

from pathlib import Path

from depcache_mcp.dep_graph import DependencyGraph
from depcache_mcp.uri_extractor import ResourceURIExtractor, URIExtractionResult


def test_exact_file_write_invalidates_only_target_and_keeps_siblings_hot(tmp_path: Path):
    ext = ResourceURIExtractor(base_dir=tmp_path)
    g = DependencyGraph()

    g.register("k_auth", ext.extract("read_file", {"path": "src/auth.py"}))
    g.register("k_test", ext.extract("read_file", {"path": "tests/test_auth.py"}))

    evicted = g.invalidate_for_mutation(ext.extract("write_file", {"path": "src/auth.py"}))
    assert evicted == {"k_auth"}
    assert g.stats()["tracked_keys"] == 1


def test_file_write_invalidates_parent_list_dir_and_grep_subtrees(tmp_path: Path):
    ext = ResourceURIExtractor(base_dir=tmp_path)
    g = DependencyGraph()

    g.register("k_list_src", ext.extract("list_dir", {"path": "src"}))
    g.register("k_grep_root", ext.extract("grep_search", {"path": "."}))
    g.register("k_list_tests", ext.extract("list_dir", {"path": "tests"}))

    evicted = g.invalidate_for_mutation(ext.extract("write_file", {"path": "src/new_module.py"}))
    assert evicted == {"k_list_src", "k_grep_root"}
    assert g.stats()["tracked_keys"] == 1  # k_list_tests remains intact


def test_directory_delete_evicts_all_nested_children_and_subtrees(tmp_path: Path):
    ext = ResourceURIExtractor(base_dir=tmp_path)
    g = DependencyGraph()

    g.register("k_a", ext.extract("read_file", {"path": "src/a.py"}))
    g.register("k_b", ext.extract("read_file", {"path": "src/sub/b.py"}))
    g.register("k_sub_list", ext.extract("list_dir", {"path": "src/sub"}))
    g.register("k_other", ext.extract("read_file", {"path": "docs/readme.md"}))

    evicted = g.invalidate_for_mutation(ext.extract("rmdir", {"path": "src"}))
    assert evicted == {"k_a", "k_b", "k_sub_list"}
    assert g.stats()["tracked_keys"] == 1  # docs/readme.md survives


def test_sql_table_mutation_evicts_joined_reads_only():
    ext = ResourceURIExtractor()
    g = DependencyGraph()

    g.register("k_join", ext.extract("run_sql", {"sql": "SELECT * FROM users JOIN orders ON users.id=orders.uid"}, "db"))
    g.register("k_products", ext.extract("run_sql", {"sql": "SELECT * FROM products"}, "db"))

    evicted = g.invalidate_for_mutation(ext.extract("run_sql", {"sql": "UPDATE orders SET status='paid'"}, "db"))
    assert evicted == {"k_join"}
    assert g.stats()["tracked_keys"] == 1


def test_rest_item_mutation_evicts_item_and_collection_list():
    ext = ResourceURIExtractor()
    g = DependencyGraph()

    g.register("k_item42", ext.extract("get_issue", {"issue_id": 42}))
    g.register("k_item99", ext.extract("get_issue", {"issue_id": 99}))
    g.register("k_list", ext.extract("list_issues", {}))

    evicted = g.invalidate_for_mutation(ext.extract("update_issue", {"issue_id": 42, "status": "closed"}))
    assert evicted == {"k_item42", "k_list"}
    assert g.stats()["tracked_keys"] == 1  # k_item99 survives


def test_wildcard_global_read_invalidated_by_targeted_mutation():
    g = DependencyGraph()
    g.register("k_global", URIExtractionResult(is_global=True))
    g.register("k_other", URIExtractionResult(exact_uris={"sql://db/products"}))
    assert g.stats()["tracked_global_reads"] == 1

    evicted = g.invalidate_for_mutation(URIExtractionResult(exact_uris={"sql://db/users"}))
    assert evicted == {"k_global"}
    assert g.stats()["tracked_global_reads"] == 0
    assert g.stats()["tracked_keys"] == 1


def test_global_mutation_clears_entire_graph():
    g = DependencyGraph()
    g.register("k1", URIExtractionResult(exact_uris={"fs:///a"}))
    g.register("k2", URIExtractionResult(exact_uris={"sql://db/t"}))
    g.register("k3", URIExtractionResult(is_global=True))

    evicted = g.invalidate_for_mutation(URIExtractionResult(is_global=True))
    assert evicted == {"k1", "k2", "k3"}
    assert g.stats() == {
        "tracked_keys": 0,
        "tracked_uris": 0,
        "tracked_subtrees": 0,
        "tracked_global_reads": 0,
    }


def test_unregister_leaves_no_dangling_entries():
    g = DependencyGraph()
    g.register("k1", URIExtractionResult(exact_uris={"fs:///a"}, subtree_uris={"subtree:fs:///dir/"}))
    g.unregister("k1")
    assert g.stats() == {
        "tracked_keys": 0,
        "tracked_uris": 0,
        "tracked_subtrees": 0,
        "tracked_global_reads": 0,
    }
