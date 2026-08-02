"""In-memory knowledge graph (Phase 2) built with NetworkX.

Holds entities (nodes) and their relationships (edges), each tagged with the source
document + page, so the web UI can render a live graph of everything ingested. The graph
is persisted to a pickle file so it survives restarts.
"""

import pickle
from pathlib import Path

import networkx as nx

from src.config import settings


class GraphEngine:
    """A persistent NetworkX knowledge graph of document entities + relations. Input: config. Output: graph ops."""

    def __init__(self, path: str | None = None) -> None:
        """Load the graph from disk if present, else start empty. Input: optional path. Output: a ready GraphEngine."""
        self.path = Path(path or settings.graph_path)
        self.graph: nx.MultiDiGraph = self._load()

    def _load(self) -> nx.MultiDiGraph:
        """Load a persisted graph or create a new empty one. Input: none. Output: a MultiDiGraph."""
        if self.path.exists():
            with self.path.open("rb") as fh:
                return pickle.load(fh)
        return nx.MultiDiGraph()

    def save(self) -> None:
        """Persist the graph to disk. Input: none. Output: none."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("wb") as fh:
            pickle.dump(self.graph, fh)

    def remove_document(self, document: str) -> None:
        """Remove a document's contribution so re-upload replaces it. Input: filename. Output: none."""
        stale_edges = [
            (u, v, k)
            for u, v, k, d in self.graph.edges(keys=True, data=True)
            if d.get("document") == document
        ]
        self.graph.remove_edges_from(stale_edges)

        orphans = []
        for node, data in self.graph.nodes(data=True):
            docs = data.get("documents", [])
            if document in docs:
                data["documents"] = [d for d in docs if d != document]
            if not data.get("documents"):
                orphans.append(node)
        self.graph.remove_nodes_from(orphans)

    def add_page_extraction(
        self, entities: list[dict], relationships: list[dict], document: str, page: int
    ) -> None:
        """Add extracted entities + relationships from one page. Input: entities, relationships, doc, page. Output: none."""
        for entity in entities:
            name = (entity.get("name") or "").strip()
            if not name:
                continue
            if self.graph.has_node(name):
                docs = self.graph.nodes[name].setdefault("documents", [])
                if document not in docs:
                    docs.append(document)
            else:
                self.graph.add_node(name, type=entity.get("type", ""), documents=[document])

        for rel in relationships:
            source = (rel.get("source") or "").strip()
            target = (rel.get("target") or "").strip()
            if not source or not target:
                continue
            for endpoint in (source, target):  # ensure endpoints exist as nodes
                if not self.graph.has_node(endpoint):
                    self.graph.add_node(endpoint, type="", documents=[document])
            self.graph.add_edge(source, target, relation=rel.get("relation", ""), document=document, page=page)

    def to_dict(self) -> dict:
        """Export the graph as JSON-friendly nodes + edges for the UI. Input: none. Output: {nodes, edges}."""
        nodes = [
            {"id": n, "type": d.get("type", ""), "documents": d.get("documents", [])}
            for n, d in self.graph.nodes(data=True)
        ]
        edges = [
            {"source": u, "target": v, "relation": d.get("relation", ""), "page": d.get("page")}
            for u, v, d in self.graph.edges(data=True)
        ]
        return {"nodes": nodes, "edges": edges}

    def stats(self) -> dict:
        """Return node/edge counts. Input: none. Output: {nodes, edges}."""
        return {"nodes": self.graph.number_of_nodes(), "edges": self.graph.number_of_edges()}
