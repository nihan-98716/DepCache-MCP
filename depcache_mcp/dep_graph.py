"""Bipartite inverted dependency graph with hierarchical subtree and wildcard-global invalidation."""

from __future__ import annotations

from collections import defaultdict

from depcache_mcp.uri_extractor import URIExtractionResult


class DependencyGraph:
    """Tracks exact, subtree, and wildcard-global Resource-URI dependencies for cached MCP results.

    Complexity:
    - register(key, uris): O(|R|)
    - unregister(key): O(|R|)
    - invalidate_for_mutation(uris): O(d + k) for exact/ancestor file, table, or REST writes,
      where d is ancestor depth and k is the number of invalidated cache keys (plus wildcard
      global-read keys, if any). Directory/subtree mutations scan tracked URIs in O(|U|).
    """

    def __init__(self) -> None:
        self._uri_to_keys: dict[str, set[str]] = defaultdict(set)
        self._key_to_uris: dict[str, set[str]] = defaultdict(set)
        self._subtree_to_keys: dict[str, set[str]] = defaultdict(set)
        self._key_to_subtrees: dict[str, set[str]] = defaultdict(set)
        self._global_read_keys: set[str] = set()

    def register(self, cache_key: str, extraction: URIExtractionResult) -> None:
        """Bind a cache key to its exact, subtree, or wildcard-global resource dependencies."""
        if extraction.is_global or (not extraction.exact_uris and not extraction.subtree_uris):
            self._global_read_keys.add(cache_key)
            return

        for uri in extraction.exact_uris:
            self._uri_to_keys[uri].add(cache_key)
            self._key_to_uris[cache_key].add(uri)

        for subtree_uri in extraction.subtree_uris:
            self._subtree_to_keys[subtree_uri].add(cache_key)
            self._key_to_subtrees[cache_key].add(subtree_uri)

    def unregister(self, cache_key: str) -> None:
        """Remove a cache key cleanly from all forward, reverse, and wildcard index maps."""
        self._global_read_keys.discard(cache_key)

        uris = self._key_to_uris.pop(cache_key, None)
        if uris:
            for uri in uris:
                keys = self._uri_to_keys.get(uri)
                if keys is not None:
                    keys.discard(cache_key)
                    if not keys:
                        del self._uri_to_keys[uri]

        subtrees = self._key_to_subtrees.pop(cache_key, None)
        if subtrees:
            for st in subtrees:
                keys = self._subtree_to_keys.get(st)
                if keys is not None:
                    keys.discard(cache_key)
                    if not keys:
                        del self._subtree_to_keys[st]

    def invalidate_for_mutation(self, extraction: URIExtractionResult) -> set[str]:
        """Return and unregister all cache keys invalidated by a mutating tool call."""
        if extraction.is_global:
            all_keys = (
                set(self._key_to_uris.keys())
                | set(self._key_to_subtrees.keys())
                | set(self._global_read_keys)
            )
            self.clear()
            return all_keys

        evicted: set[str] = set()

        # 0. Any mutation conservatively invalidates wildcard/unknown-resource cached reads.
        if self._global_read_keys:
            evicted.update(self._global_read_keys)

        # 1. Exact URI matches (e.g., write_file("a.py") -> read_file("a.py"))
        for uri in extraction.exact_uris:
            evicted.update(self._uri_to_keys.get(uri, ()))
            dir_variant = uri if uri.endswith("/") else f"{uri}/"
            evicted.update(self._uri_to_keys.get(dir_variant, ()))
            evicted.update(self._subtree_to_keys.get(f"subtree:{dir_variant}", ()))

        # 2. Ancestor subtree listeners (e.g., write_file("src/new.py") -> list_dir("src/"), grep("src/"))
        for anc in extraction.ancestor_uris:
            anc_dir = anc if anc.endswith("/") else f"{anc}/"
            evicted.update(self._subtree_to_keys.get(f"subtree:{anc_dir}", ()))
            evicted.update(self._uri_to_keys.get(anc_dir, ()))

        # 3. Directory/subtree operations (e.g., rmdir("src"), rename("src", "lib")):
        #    evict all cached child URIs and child subtrees under that prefix.
        if extraction.is_directory_op:
            prefixes = [u if u.endswith("/") else f"{u}/" for u in extraction.exact_uris]
            for uri, keys in list(self._uri_to_keys.items()):
                if any(uri.startswith(p) for p in prefixes):
                    evicted.update(keys)
            for st_uri, keys in list(self._subtree_to_keys.items()):
                raw_st = st_uri.removeprefix("subtree:")
                if any(raw_st.startswith(p) for p in prefixes):
                    evicted.update(keys)

        for key in evicted:
            self.unregister(key)

        return evicted

    def clear(self) -> None:
        """Remove all tracked dependencies."""
        self._uri_to_keys.clear()
        self._key_to_uris.clear()
        self._subtree_to_keys.clear()
        self._key_to_subtrees.clear()
        self._global_read_keys.clear()

    def stats(self) -> dict[str, int]:
        """Return current graph cardinalities for telemetry and memory checks."""
        return {
            "tracked_keys": len(
                set(self._key_to_uris.keys())
                | set(self._key_to_subtrees.keys())
                | self._global_read_keys
            ),
            "tracked_uris": len(self._uri_to_keys),
            "tracked_subtrees": len(self._subtree_to_keys),
            "tracked_global_reads": len(self._global_read_keys),
        }
