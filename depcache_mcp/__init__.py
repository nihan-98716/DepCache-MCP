"""DepCache-MCP: Mutation-aware resource-dependency caching proxy for MCP servers."""

from depcache_mcp.admission import AdaptiveAdmissionController, AdmissionConfig
from depcache_mcp.cache_engine import CacheEngine, CacheStrategy, TelemetryEvent
from depcache_mcp.classifier import ToolClass, ToolClassifier
from depcache_mcp.dep_graph import DependencyGraph
from depcache_mcp.protocol import MCPProxy
from depcache_mcp.uri_extractor import ResourceURIExtractor, URIExtractionResult

__all__ = [
    "AdaptiveAdmissionController",
    "AdmissionConfig",
    "CacheEngine",
    "CacheStrategy",
    "DependencyGraph",
    "MCPProxy",
    "ResourceURIExtractor",
    "TelemetryEvent",
    "ToolClass",
    "ToolClassifier",
    "URIExtractionResult",
]
