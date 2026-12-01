
from __future__ import annotations

import argparse
import json
import logging
import os
import posixpath
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Collection, Iterable, Literal, Mapping, Optional

import networkx as nx

from config import Settings, configure_logging, get_settings
from core.ingestor import SourceFile, decode_source, discover_files, resolve_source
from core.languages import (
    Definition,
    DefinitionIndex,
    ImportBinding,
    ImportRecord,
    LanguageSpec,
    base_class_names,
    extract_calls,
    extract_definitions,
    extract_imports,
    get_spec_for_path,
    import_candidates,
    make_node_id,
    module_name_for,
    parse_go_mod,
    parse_source,
    submodule_name,
)
from core.models import (
    EXTERNAL_PREFIX,
    UNRESOLVED_PREFIX,
    ChunkKind,
    EdgeKind,
    GraphEdge,
    GraphNode,
    GraphNodeKind,
    GraphPath,
    Resolution,
)

logger = logging.getLogger(__name__)

Direction = Literal["in", "out", "both"]
_GRAPH_FORMAT_VERSION = 1
#: Import specifiers that conventionally mean "a path alias into the repo".
_JS_ALIAS_PREFIXES = ("@/", "~/", "#")


# Result types


@dataclass
class Neighborhood:
    """Result of ``CodeGraph.neighborhood``."""

    #: Paths oriented along edge direction; 1-hop paths first, then 2-hop.
    paths: list[GraphPath] = field(default_factory=list)
    #: Distinct nodes reached (seeds excluded).
    nodes: list[str] = field(default_factory=list)
    #: True when the ``max_nodes`` cap rejected at least one candidate.
    truncated: bool = False


@dataclass
class GraphMetrics:
    """Whole-graph rankings and groupings (see module docstring)."""

    pagerank: dict[str, float] = field(default_factory=dict)
    #: Weakly connected components of the real-node graph, largest first.
    components: list[list[str]] = field(default_factory=list)
    #: Louvain communities of file node ids (file-level import/call graph), largest first.
    communities: list[list[str]] = field(default_factory=list)


def pagerank(graph: nx.DiGraph, alpha: float = 0.85, max_iter: int = 200, tol: float = 1e-10) -> dict[str, float]:
    """Weighted PageRank by power iteration (pure Python; avoids networkx's scipy dependency).

    Dangling nodes (no out-weight) redistribute their rank uniformly. Raises
    ``RuntimeError`` if it does not converge within ``max_iter`` iterations.
    """
    nodes = sorted(graph.nodes)
    n = len(nodes)
    if n == 0:
        return {}
    rank = {node: 1.0 / n for node in nodes}
    out_weight = {node: sum(d.get("weight", 1.0) for _, _, d in graph.out_edges(node, data=True)) for node in nodes}
    for _ in range(max_iter):
        dangling = sum(rank[node] for node in nodes if out_weight[node] == 0.0)
        base = (1.0 - alpha) / n + alpha * dangling / n
        new = {node: base for node in nodes}
        for u, v, data in graph.edges(data=True):
            if out_weight[u] > 0.0:
                new[v] += alpha * rank[u] * data.get("weight", 1.0) / out_weight[u]
        delta = sum(abs(new[node] - rank[node]) for node in nodes)
        rank = new
        if delta < n * tol:
            return rank
    raise RuntimeError("PageRank did not converge")


# CodeGraph (query side)


class CodeGraph:
    """A built code graph plus query, ranking and persistence helpers."""

    def __init__(self, graph: nx.MultiDiGraph, stats: Optional[dict[str, Any]] = None, settings: Optional[Settings] = None) -> None:
        self.g = graph
        self.stats: dict[str, Any] = stats or {}
        self._cfg = settings or get_settings()
        self.metrics = self._compute_metrics()

    # ---- basic access ------------------------------------------------- #

    def __contains__(self, node_id: object) -> bool:
        return node_id in self.g

    @property
    def node_count(self) -> int:
        """Number of nodes including placeholders."""
        return self.g.number_of_nodes()

    @property
    def edge_count(self) -> int:
        """Number of edges."""
        return self.g.number_of_edges()

    def is_placeholder(self, node_id: str) -> bool:
        """True for ``external``/``unresolved`` nodes."""
        return self.g.nodes[node_id].get("kind") in (GraphNodeKind.EXTERNAL.value, GraphNodeKind.UNRESOLVED.value)

    def get_node(self, node_id: str) -> Optional[GraphNode]:
        """Return the node as a pydantic model, or ``None`` if unknown."""
        if node_id not in self.g:
            return None
        data = self.g.nodes[node_id]
        return GraphNode(
            node_id=node_id,
            kind=GraphNodeKind(data["kind"]),
            name=data.get("name", node_id),
            file_path=data.get("file_path"),
            start_line=data.get("start_line"),
            end_line=data.get("end_line"),
            language=data.get("language"),
            signature=data.get("signature"),
            is_method=bool(data.get("is_method", False)),
        )

    def nodes_in_file(self, rel_path: str) -> list[str]:
        """Real node ids (file, classes, functions) defined in ``rel_path``."""
        return [n for n, d in self.g.nodes(data=True) if d.get("file_path") == rel_path]

    def file_import_edges(self, resolved_only: bool = True) -> list[tuple[str, str]]:
        """File->File import edges (for the repo map's file-level import graph)."""
        out: list[tuple[str, str]] = []
        for u, v, data in self.g.edges(data=True):
            if data["kind"] != EdgeKind.IMPORTS.value:
                continue
            if self.is_placeholder(v):
                continue
            if resolved_only and data["resolution"] != Resolution.RESOLVED.value:
                continue
            out.append((u, v))
        return out

    def callers(self, node_id: str) -> list[str]:
        """Direct callers of ``node_id`` (any resolution)."""
        return sorted({u for u, _, d in self.g.in_edges(node_id, data=True) if d["kind"] == EdgeKind.CALLS.value})

    def callees(self, node_id: str) -> list[str]:
        """Direct callees of ``node_id`` (any resolution, placeholders included)."""
        return sorted({v for _, v, d in self.g.out_edges(node_id, data=True) if d["kind"] == EdgeKind.CALLS.value})

    def top_nodes(self, k: int, kinds: Optional[Collection[GraphNodeKind]] = None) -> list[tuple[str, float]]:
        """Top-``k`` real nodes by PageRank, optionally restricted to ``kinds``."""
        wanted = {kind.value for kind in kinds} if kinds else None
        ranked = [
            (n, score)
            for n, score in self.metrics.pagerank.items()
            if wanted is None or self.g.nodes[n]["kind"] in wanted
        ]
        ranked.sort(key=lambda item: (-item[1], item[0]))
        return ranked[:k]

    # ---- neighbourhood ------------------------------------------------ #

    def neighborhood(
        self,
        node_ids: Iterable[str],
        hops: int = 1,
        direction: Direction = "both",
        max_nodes: Optional[int] = None,
        kinds: Collection[EdgeKind] = (EdgeKind.CALLS, EdgeKind.IMPORTS),
        include_placeholders: bool = True,
    ) -> Neighborhood:
        """Expand from ``node_ids`` (the retrieved chunks' nodes) by 1 or 2 hops.

        * ``direction="out"`` follows edges forward (callees, imported files),
          ``"in"`` backwards (callers, importers), ``"both"`` = union of the two.
        * Paths are *direction-consistent chains* (``a->b->c`` or ``c->b->a``);
          mixed ``a->seed->b`` shapes are not generated.
        * Placeholders are leaves: they may end a path but are never expanded.
        * Candidates are ranked real-resolved first, then external, then
          unresolved, then by PageRank. Both the number of distinct new nodes
          and the number of paths are capped at ``max_nodes``; 1-hop paths are
          chosen before 2-hop ones.
        """
        if hops not in (1, 2):
            raise ValueError("hops must be 1 or 2")
        cap = max_nodes if max_nodes is not None else self._cfg.graph_max_nodes
        edge_kinds = {k.value for k in kinds}
        seeds = [n for n in dict.fromkeys(node_ids) if n in self.g and not self.is_placeholder(n)]
        unknown = [n for n in dict.fromkeys(node_ids) if n not in self.g]
        if unknown:
            logger.debug("neighborhood: %d seed ids not in graph (e.g. %s)", len(unknown), unknown[:3])

        directions = ("out", "in") if direction == "both" else (direction,)
        # frontier items: (nodes_tuple, edges_tuple, direction) in edge orientation
        frontier: list[tuple[tuple[str, ...], tuple[GraphEdge, ...], str]] = [
            ((s,), (), d) for s in seeds for d in directions
        ]
        reached: set[str] = set()
        result = Neighborhood()
        seen_paths: set[tuple[Any, ...]] = set()
        pagerank = self.metrics.pagerank

        for _ in range(hops):
            candidates: list[tuple[tuple[Any, ...], tuple[str, ...], tuple[GraphEdge, ...], str, str]] = []
            for nodes, edges, d in frontier:
                tip = nodes[-1] if d == "out" else nodes[0]
                if self.is_placeholder(tip):
                    continue
                edge_iter = self.g.out_edges(tip, data=True) if d == "out" else self.g.in_edges(tip, data=True)
                for u, v, data in edge_iter:
                    if data["kind"] not in edge_kinds:
                        continue
                    neighbour = v if d == "out" else u
                    if neighbour in nodes:
                        continue
                    placeholder = self.is_placeholder(neighbour)
                    if placeholder and not include_placeholders:
                        continue
                    edge = self._edge_model(u, v, data)
                    new_nodes = (*nodes, neighbour) if d == "out" else (neighbour, *nodes)
                    new_edges = (*edges, edge) if d == "out" else (edge, *edges)
                    class_rank = self._placeholder_rank(neighbour)
                    sort_key = (class_rank, -pagerank.get(neighbour, 0.0), neighbour, d)
                    candidates.append((sort_key, new_nodes, new_edges, neighbour, d))
            candidates.sort(key=lambda c: c[0])

            next_frontier: list[tuple[tuple[str, ...], tuple[GraphEdge, ...], str]] = []
            for _key, nodes, edges, neighbour, d in candidates:
                signature = (nodes, tuple(e.kind for e in edges))
                if signature in seen_paths:
                    continue
                adds_node = neighbour not in reached and neighbour not in seeds
                if len(result.paths) >= cap or (adds_node and len(reached) >= cap):
                    result.truncated = True
                    continue
                seen_paths.add(signature)
                if adds_node:
                    reached.add(neighbour)
                    result.nodes.append(neighbour)
                result.paths.append(GraphPath(nodes=list(nodes), edges=list(edges)))
                next_frontier.append((nodes, edges, d))
            frontier = next_frontier

        result.paths.sort(key=lambda p: p.hops)  # stable: 1-hop paths first, order otherwise kept
        return result

    def _placeholder_rank(self, node_id: str) -> int:
        kind = self.g.nodes[node_id]["kind"]
        if kind == GraphNodeKind.EXTERNAL.value:
            return 1
        return 2 if kind == GraphNodeKind.UNRESOLVED.value else 0

    @staticmethod
    def _edge_model(source: str, target: str, data: Mapping[str, Any]) -> GraphEdge:
        lines = data.get("lines") or []
        return GraphEdge(
            source=source,
            target=target,
            kind=EdgeKind(data["kind"]),
            resolution=Resolution(data["resolution"]),
            line=lines[0] if lines else None,
        )

    # ---- metrics ------------------------------------------------------- #

    def _compute_metrics(self) -> GraphMetrics:
        """PageRank, weakly connected components, and Louvain file communities."""
        cfg = self._cfg
        real = [n for n in self.g.nodes if not self.is_placeholder(n)]
        metrics = GraphMetrics()
        if not real:
            return metrics
        weights = {
            EdgeKind.CALLS.value: cfg.pagerank_weight_calls,
            EdgeKind.IMPORTS.value: cfg.pagerank_weight_imports,
            EdgeKind.DEFINES.value: cfg.pagerank_weight_defines,
        }
        digraph = nx.DiGraph()
        digraph.add_nodes_from(real)
        for u, v, data in self.g.edges(data=True):
            if self.is_placeholder(u) or self.is_placeholder(v):
                continue
            w = weights.get(data["kind"], 0.0)
            if w > 0:
                previous = digraph.get_edge_data(u, v, default={"weight": 0.0})["weight"]
                digraph.add_edge(u, v, weight=previous + w)
        try:
            metrics.pagerank = pagerank(digraph, alpha=cfg.pagerank_damping)
        except RuntimeError:
            logger.warning("PageRank did not converge; falling back to in-degree centrality")
            metrics.pagerank = nx.in_degree_centrality(digraph)

        components = [sorted(c) for c in nx.weakly_connected_components(digraph)]
        components.sort(key=lambda c: (-len(c), c[0]))
        metrics.components = components

        file_graph = nx.Graph()
        files = [n for n in real if self.g.nodes[n]["kind"] == GraphNodeKind.FILE.value]
        file_graph.add_nodes_from(files)
        for u, v, data in self.g.edges(data=True):
            if data["kind"] == EdgeKind.DEFINES.value or self.is_placeholder(u) or self.is_placeholder(v):
                continue
            fu, fv = self.g.nodes[u].get("file_path"), self.g.nodes[v].get("file_path")
            if fu and fv and fu != fv and fu in file_graph and fv in file_graph:
                previous = file_graph.get_edge_data(fu, fv, default={"weight": 0})["weight"]
                file_graph.add_edge(fu, fv, weight=previous + 1)
        if files:
            groups = nx.community.louvain_communities(file_graph, weight="weight", seed=cfg.graph_community_seed)
            metrics.communities = sorted((sorted(c) for c in groups), key=lambda c: (-len(c), c[0]))
        return metrics

    # ---- persistence ---------------------------------------------------- #

    def save(self, path: Path) -> None:
        """Write the graph (node-link JSON + stats) atomically."""
        payload = {
            "format": _GRAPH_FORMAT_VERSION,
            "stats": self.stats,
            "graph": nx.node_link_data(self.g, edges="edges"),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path, settings: Optional[Settings] = None) -> "CodeGraph":
        """Load a graph written by ``save`` (metrics are recomputed)."""
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("format") != _GRAPH_FORMAT_VERSION:
            raise ValueError(f"Unsupported graph format {payload.get('format')!r}; re-index the repository.")
        graph = nx.node_link_graph(payload["graph"], edges="edges")
        return cls(graph, payload.get("stats", {}), settings)


# Builder (resolution logic)


@dataclass(frozen=True)
class _ModuleTarget:
    """What an import's module string points at."""

    status: Literal["local", "external", "unresolved"]
    files: tuple[str, ...] = ()
    name: str = ""


@dataclass
class _Binding:
    """A local name introduced by an import, plus where it leads."""

    binding: ImportBinding
    target: _ModuleTarget
    #: True if the name refers to a module (module import or imported submodule).
    as_module: bool


@dataclass
class _FileFacts:
    """Everything parsed from one file."""

    rel_path: str
    spec: LanguageSpec
    module: str
    line_count: int
    defs: list[Definition]
    imports: list[ImportRecord]
    calls: list[Any]
    node_ids: dict[int, str]
    index: DefinitionIndex
    children: dict[int, list[Definition]]
    #: Top-level (non-method) definitions by simple name.
    top_level: dict[str, list[Definition]]
    bindings: dict[str, _Binding] = field(default_factory=dict)
    wildcards: list[_ModuleTarget] = field(default_factory=list)


@dataclass(frozen=True)
class _Ref:
    """Outcome of resolving one call."""

    kind: Literal["node", "external", "unresolved", "skip"]
    value: str = ""


class GraphBuilder:
    """Builds a ``CodeGraph`` from source files."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self._cfg = settings or get_settings()

    def build(self, root: Path, files: Iterable[SourceFile]) -> CodeGraph:
        """Read ``files`` under ``root`` and build the graph (``go.mod`` at root is honoured)."""
        sources: dict[str, bytes] = {}
        for source_file in files:
            try:
                sources[source_file.rel_path] = source_file.abs_path.read_bytes()
            except OSError as exc:
                logger.warning("Graph: skipping unreadable %s: %s", source_file.rel_path, exc)
        go_module: Optional[str] = None
        go_mod = root / "go.mod"
        if go_mod.is_file():
            go_module = parse_go_mod(go_mod.read_text(encoding="utf-8", errors="replace"))
        return self.build_from_sources(sources, go_module=go_module)

    def build_from_sources(self, sources: Mapping[str, bytes], *, go_module: Optional[str] = None) -> CodeGraph:
        """Build from in-memory ``{rel_path: bytes}``. Pure; this is what tests call."""
        return _GraphBuild(self._cfg, sources, go_module).run()


class _GraphBuild:
    """One build run (holds all intermediate indexes)."""

    def __init__(self, cfg: Settings, sources: Mapping[str, bytes], go_module: Optional[str]) -> None:
        self.cfg = cfg
        self.sources = sources
        self.go_module = go_module
        self.g = nx.MultiDiGraph()
        self.files: dict[str, _FileFacts] = {}
        self.stats: Counter[str] = Counter()
        # indexes
        self.dir_files: dict[str, list[str]] = defaultdict(list)  # Go packages
        self.local_names: set[str] = set()
        self.suffix_index: dict[str, list[str]] = defaultdict(list)
        self.class_members: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        self.go_types: dict[tuple[str, str], list[str]] = defaultdict(list)
        self.go_methods: dict[tuple[str, str], dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        self.class_defs: dict[str, tuple[_FileFacts, Definition]] = {}
        self._bases_cache: dict[str, list[str]] = {}

    # Orchestration

    def run(self) -> CodeGraph:
        self._parse_all()
        self._build_indexes()
        self._add_nodes_and_defines()
        self._process_imports()
        self._process_calls()
        stats: dict[str, Any] = dict(self.stats)
        stats["files"] = len(self.files)
        stats["nodes"] = self.g.number_of_nodes()
        stats["edges"] = self.g.number_of_edges()
        total = stats.get("calls_total", 0)
        # "local" counts only calls linked to a real node of this repo; "known" also counts
        # calls identified as going to an external name (not verified to exist).
        stats["calls_local_ratio"] = round(stats.get("calls_resolved", 0) / total, 3) if total else None
        stats["calls_known_ratio"] = round((stats.get("calls_resolved", 0) + stats.get("calls_external", 0)) / total, 3) if total else None
        logger.info("Graph built: %d nodes, %d edges, %d call sites (%s)", stats["nodes"], stats["edges"], total, dict(self.stats))
        return CodeGraph(self.g, stats, self.cfg)

    # Phase 1: parse

    def _parse_all(self) -> None:
        for rel_path in sorted(self.sources):
            spec = get_spec_for_path(rel_path)
            if spec is None:
                continue
            text, _ = decode_source(self.sources[rel_path])
            data = text.encode("utf-8")
            defs: list[Definition] = []
            imports: list[ImportRecord] = []
            calls: list[Any] = []
            try:
                tree = parse_source(spec, data)
                defs = extract_definitions(spec, tree.root_node, data)
                imports = extract_imports(spec, tree.root_node, data)
                calls = extract_calls(spec, tree.root_node, data)
            except Exception:  # noqa: BLE001 - one bad file must not sink the graph
                logger.exception("Graph: parsing failed for %s; file kept without definitions", rel_path)
                self.stats["files_failed"] += 1
            module = module_name_for(spec, rel_path)
            node_ids = {id(d): make_node_id(module, d.qualified_name) for d in defs}
            children: dict[int, list[Definition]] = defaultdict(list)
            top_level: dict[str, list[Definition]] = defaultdict(list)
            for d in defs:
                if d.parent is not None:
                    children[id(d.parent)].append(d)
                elif d.kind is not ChunkKind.METHOD:
                    top_level[d.name].append(d)
            line_count = text.count("\n") + (0 if not text or text.endswith("\n") else 1)
            self.files[rel_path] = _FileFacts(
                rel_path, spec, module, max(line_count, 1), defs, imports, calls, node_ids,
                DefinitionIndex(defs), children, top_level,
            )

    # Phase 2: indexes

    def _build_indexes(self) -> None:
        for rel_path, facts in self.files.items():
            parts = rel_path.split("/")
            self.local_names.update(parts[:-1])
            self.local_names.add(posixpath.splitext(parts[-1])[0])
            for i in range(len(parts)):
                self.suffix_index["/".join(parts[i:])].append(rel_path)
            directory = posixpath.dirname(rel_path)
            if facts.spec.import_resolution == "go":
                self.dir_files[directory].append(rel_path)
            for d in facts.defs:
                node_id = facts.node_ids[id(d)]
                if d.kind is ChunkKind.CLASS:
                    self.class_defs[node_id] = (facts, d)
                    if facts.spec.import_resolution == "go":
                        self.go_types[(directory, d.name)].append(node_id)
                if d.receiver_type:  # Go method
                    self.go_methods[(directory, d.receiver_type)][d.name].append(node_id)
                elif d.parent is not None and d.parent.kind is ChunkKind.CLASS:
                    self.class_members[facts.node_ids[id(d.parent)]][d.name].append(node_id)
        for key, methods in self.go_methods.items():  # attach Go methods to their (single) type
            owners = self.go_types.get(key, [])
            if len(owners) == 1:
                for name, ids in methods.items():
                    self.class_members[owners[0]][name].extend(ids)

    # Phase 3: nodes and ``defines`` edges

    def _add_nodes_and_defines(self) -> None:
        # Pass 1: every node first (an edge to a not-yet-added node would auto-create it bare).
        for rel_path, facts in self.files.items():
            self._add_node(
                rel_path, GraphNodeKind.FILE, posixpath.basename(rel_path), rel_path, 1, facts.line_count, facts.spec.name
            )
            for d in facts.defs:
                kind = GraphNodeKind.CLASS if d.kind is ChunkKind.CLASS else GraphNodeKind.FUNCTION
                self._add_node(
                    facts.node_ids[id(d)], kind, d.name, rel_path, d.start_line, d.end_line, facts.spec.name,
                    signature=d.signature, is_method=d.kind is ChunkKind.METHOD,
                )
        # Pass 2: ``defines`` edges.
        for rel_path, facts in self.files.items():
            directory = posixpath.dirname(rel_path)
            for d in facts.defs:
                if d.receiver_type:  # Go method: owned by its type, possibly from another file
                    owners = self.go_types.get((directory, d.receiver_type), [])
                    owner = owners[0] if len(owners) == 1 else rel_path
                elif d.parent is not None:
                    owner = facts.node_ids[id(d.parent)]
                else:
                    owner = rel_path
                self._add_edge(owner, facts.node_ids[id(d)], EdgeKind.DEFINES, Resolution.RESOLVED)

    def _add_node(
        self, node_id: str, kind: GraphNodeKind, name: str, file_path: Optional[str],
        start: Optional[int], end: Optional[int], language: Optional[str], **extra: Any,
    ) -> None:
        if node_id in self.g and self.g.nodes[node_id].get("file_path") != file_path:
            logger.warning("Graph: node id collision for %r (%s vs %s); keeping the later one",
                           node_id, self.g.nodes[node_id].get("file_path"), file_path)
            self.stats["node_id_collisions"] += 1
        self.g.add_node(node_id, kind=kind.value, name=name, file_path=file_path,
                        start_line=start, end_line=end, language=language, **extra)

    def _placeholder(self, prefix: str, text: str, kind: GraphNodeKind) -> str:
        node_id = f"{prefix}{text}"
        if node_id not in self.g:
            self.g.add_node(node_id, kind=kind.value, name=text, file_path=None, start_line=None,
                            end_line=None, language=None)
        return node_id

    def _add_edge(self, source: str, target: str, kind: EdgeKind, resolution: Resolution, line: Optional[int] = None) -> None:
        key = kind.value
        if self.g.has_edge(source, target, key):
            data = self.g.edges[source, target, key]
            data["count"] += 1
            if line is not None and len(data["lines"]) < self.cfg.graph_max_edge_lines and line not in data["lines"]:
                data["lines"].append(line)
            return
        self.g.add_edge(source, target, key=key, kind=key, resolution=resolution.value,
                        lines=[line] if line is not None else [], count=1)

    # Phase 4: imports

    def _process_imports(self) -> None:
        for rel_path, facts in self.files.items():
            for record in facts.imports:
                self.stats["imports_total"] += 1
                target = self._module_target(facts, record.module)
                submodule_hits = [self._register_binding(facts, record, b, target) for b in record.bindings]
                # ``from . import sib`` without an __init__.py: the package is not a file,
                # but the submodule imports are real, so no unresolved edge for "." itself.
                if not (target.status == "unresolved" and submodule_hits and all(submodule_hits)):
                    self._add_import_edges(rel_path, record, target)

    def _add_import_edges(self, source: str, record: ImportRecord, target: _ModuleTarget) -> None:
        if target.status == "local":
            self.stats["imports_local"] += 1
            for path in target.files:
                self._add_edge(source, path, EdgeKind.IMPORTS, Resolution.RESOLVED, record.line)
        elif target.status == "external":
            self.stats["imports_external"] += 1
            node = self._placeholder(EXTERNAL_PREFIX, target.name, GraphNodeKind.EXTERNAL)
            self._add_edge(source, node, EdgeKind.IMPORTS, Resolution.RESOLVED, record.line)
        else:
            self.stats["imports_unresolved"] += 1
            node = self._placeholder(UNRESOLVED_PREFIX, target.name, GraphNodeKind.UNRESOLVED)
            self._add_edge(source, node, EdgeKind.IMPORTS, Resolution.UNRESOLVED, record.line)

    def _register_binding(self, facts: _FileFacts, record: ImportRecord, binding: ImportBinding, target: _ModuleTarget) -> bool:
        """Record the bound name. Returns True if it resolved to a Python submodule file."""
        if binding.kind == "wildcard":
            facts.wildcards.append(target)
            return False
        as_module = binding.kind == "module"
        effective = target
        is_submodule = False
        if binding.kind == "symbol" and facts.spec.import_resolution == "python" and binding.imported_name:
            sub = self._python_submodule(facts, record.module, binding.imported_name)  # ``from pkg import mod``
            if sub is not None:
                effective, as_module, is_submodule = _ModuleTarget("local", (sub,), record.module), True, True
                self._add_edge(facts.rel_path, sub, EdgeKind.IMPORTS, Resolution.RESOLVED, record.line)
        facts.bindings[binding.local_name] = _Binding(binding, effective, as_module)
        return is_submodule

    def _python_submodule(self, facts: _FileFacts, module: str, name: str) -> Optional[str]:
        full = submodule_name(module, name)
        found = [c for c in import_candidates(facts.spec, facts.rel_path, full) if c in self.files]
        return found[0] if len(found) == 1 else None

    def _module_target(self, facts: _FileFacts, module: str) -> _ModuleTarget:
        """Resolve an import's module string to local files, an external name, or unresolved."""
        spec = facts.spec
        kind = spec.import_resolution
        candidates = import_candidates(spec, facts.rel_path, module, go_module=self.go_module)

        if kind == "go":
            if not candidates:
                return _ModuleTarget("external", name=module)
            pkg_files = tuple(sorted(f for f in self.dir_files.get(candidates[0] if candidates[0] != "." else "", []) if not f.endswith("_test.go")))
            return _ModuleTarget("local", pkg_files, module) if pkg_files else _ModuleTarget("unresolved", name=module)

        existing = [c for c in candidates if c in self.files]
        if len(existing) == 1:
            return _ModuleTarget("local", (existing[0],), module)
        if len(existing) > 1:
            return _ModuleTarget("unresolved", name=module)  # ambiguous: do not guess

        if kind == "python":
            if module.startswith("."):
                return _ModuleTarget("unresolved", name=module)
            top = module.split(".")[0]
            if top in sys.stdlib_module_names:
                return _ModuleTarget("external", name=module)
            matches = self._suffix_matches(candidates)
            if len(matches) == 1:
                return _ModuleTarget("local", (matches[0],), module)
            if len(matches) > 1:
                return _ModuleTarget("unresolved", name=module)
            return _ModuleTarget("unresolved" if top in self.local_names else "external", name=module)

        # js / ts
        if module.startswith("."):
            return _ModuleTarget("unresolved", name=module)
        if module.startswith(_JS_ALIAS_PREFIXES) or module.split("/")[0] in self.local_names:
            return _ModuleTarget("unresolved", name=module)  # probable path alias into the repo
        return _ModuleTarget("external", name=module)

    def _suffix_matches(self, candidates: Iterable[str]) -> list[str]:
        """Unique repo files whose path ends with a candidate (``src/`` layouts)."""
        found: list[str] = []
        for candidate in candidates:
            found.extend(self.suffix_index.get(candidate, []))
        return list(dict.fromkeys(found))

    # Phase 5: calls

    def _process_calls(self) -> None:
        for rel_path, facts in self.files.items():
            for call in facts.calls:
                enclosing = facts.index.innermost(call.start_byte)
                source = facts.node_ids[id(enclosing)] if enclosing is not None else rel_path
                ref = self._resolve_call(facts, call, enclosing)
                if ref.kind == "skip":
                    self.stats["calls_builtin_skipped"] += 1
                    continue
                self.stats["calls_total"] += 1
                if ref.kind == "node":
                    self.stats["calls_resolved"] += 1
                    self._add_edge(source, ref.value, EdgeKind.CALLS, Resolution.RESOLVED, call.line)
                elif ref.kind == "external":
                    self.stats["calls_external"] += 1
                    node = self._placeholder(EXTERNAL_PREFIX, ref.value, GraphNodeKind.EXTERNAL)
                    self._add_edge(source, node, EdgeKind.CALLS, Resolution.RESOLVED, call.line)
                else:
                    self.stats["calls_unresolved"] += 1
                    node = self._placeholder(UNRESOLVED_PREFIX, ref.value, GraphNodeKind.UNRESOLVED)
                    self._add_edge(source, node, EdgeKind.CALLS, Resolution.UNRESOLVED, call.line)

    def _resolve_call(self, facts: _FileFacts, call: Any, enclosing: Optional[Definition]) -> _Ref:
        spec, name, receiver = facts.spec, call.name, call.receiver
        if receiver is None:
            return self._resolve_bare(facts, name, enclosing)

        display = f"{receiver}.{name}" if call.receiver_is_simple else f"?.{name}"
        if receiver in ("super()", "super") and spec.import_resolution in ("python", "js"):
            cls = self._enclosing_class(enclosing, facts)
            return self._member_ref(self._find_member(cls, name, skip_self=True), display) if cls else _Ref("unresolved", display)
        if receiver in spec.self_receivers:
            cls = self._enclosing_class(enclosing, facts)
            return self._member_ref(self._find_member(cls, name), display) if cls else _Ref("unresolved", display)
        if spec.import_resolution == "go":
            owner = self._go_receiver_type(enclosing, receiver)
            if owner:
                directory = posixpath.dirname(facts.rel_path)
                return self._ids_ref(self.go_methods.get((directory, owner), {}).get(name, []), display)
        if not call.receiver_is_simple:
            return _Ref("unresolved", display)
        return self._resolve_qualified(facts, receiver.split("."), name, display)

    # ---- bare calls ---------------------------------------------------- #

    def _resolve_bare(self, facts: _FileFacts, name: str, enclosing: Optional[Definition]) -> _Ref:
        scope = enclosing
        while scope is not None:  # lexical: functions nested in enclosing functions
            if scope.kind is not ChunkKind.CLASS:
                nested = [c for c in facts.children.get(id(scope), []) if c.name == name and c.kind is not ChunkKind.METHOD]
                if nested:
                    return self._ids_ref([facts.node_ids[id(c)] for c in nested], name)
            scope = scope.parent
        scope_files = self._scope_files(facts)
        hits = self._exported(scope_files, name, self.cfg.graph_reexport_depth, set())
        if hits:
            return self._ids_ref(hits, name)
        binding = facts.bindings.get(name)
        if binding is not None:
            return self._through_binding(binding, [], name, name, bare=True)
        wild: list[str] = []
        for target in facts.wildcards:
            if target.status == "local":
                wild.extend(self._exported(target.files, name, self.cfg.graph_reexport_depth, set()))
        if wild:
            return self._ids_ref(list(dict.fromkeys(wild)), name)
        if name in facts.spec.builtin_names:
            return _Ref("skip")
        return _Ref("unresolved", name)

    # ---- qualified calls ------------------------------------------------ #

    def _resolve_qualified(self, facts: _FileFacts, parts: list[str], name: str, display: str) -> _Ref:
        for i in range(len(parts), 0, -1):
            binding = facts.bindings.get(".".join(parts[:i]))
            if binding is not None:
                return self._through_binding(binding, parts[i:], name, display, bare=False)
        if len(parts) == 1:
            hits = self._exported(self._scope_files(facts), parts[0], self.cfg.graph_reexport_depth, set())
            if len(hits) == 1 and hits[0] in self.class_defs:  # ``Class.static_method()``
                return self._member_ref(self._find_member(hits[0], name), display)
            if not hits and parts[0] in facts.spec.builtin_names:
                return _Ref("skip")
        return _Ref("unresolved", display)

    def _through_binding(self, binding: _Binding, rest: list[str], name: str, display: str, *, bare: bool) -> _Ref:
        target, bound = binding.target, binding.binding
        imported = bound.imported_name
        if target.status == "external":
            base = target.name if imported in (None, "default") else f"{target.name}.{imported}"
            tail = [] if bare else [*rest, name]
            return _Ref("external", ".".join([base, *tail]))
        if target.status == "unresolved" or rest:
            return _Ref("unresolved", display)
        depth = self.cfg.graph_reexport_depth
        if binding.as_module:
            return self._ids_ref(self._exported(target.files, name, depth, set()), display) if not bare else _Ref("unresolved", display)
        if imported in (None, "default"):
            return _Ref("unresolved", display)
        symbols = self._exported(target.files, imported, depth, set())
        if bare:
            return self._ids_ref(symbols, display)
        if len(symbols) == 1 and symbols[0] in self.class_defs:
            return self._member_ref(self._find_member(symbols[0], name), display)
        return _Ref("unresolved", display)

    # ---- helpers: scopes, exports, members -------------------------------- #

    def _scope_files(self, facts: _FileFacts) -> list[str]:
        """Files forming a module-level scope: the file itself, or the Go package."""
        if facts.spec.import_resolution == "go":
            return self.dir_files.get(posixpath.dirname(facts.rel_path), [facts.rel_path])
        return [facts.rel_path]

    def _exported(self, files: Iterable[str], name: str, depth: int, seen: set[tuple[str, str]]) -> list[str]:
        """Top-level definitions named ``name`` in ``files``, following re-exports."""
        found: list[str] = []
        for path in files:
            if (path, name) in seen:
                continue
            seen.add((path, name))
            facts = self.files.get(path)
            if facts is None:
                continue
            direct = [facts.node_ids[id(d)] for d in facts.top_level.get(name, [])]
            if direct:
                found.extend(direct)
                continue
            if depth <= 0:
                continue
            binding = facts.bindings.get(name)
            if binding and not binding.as_module and binding.target.status == "local" and binding.binding.imported_name not in (None, "default"):
                found.extend(self._exported(binding.target.files, binding.binding.imported_name or name, depth - 1, seen))
            for wildcard in facts.wildcards:
                if wildcard.status == "local":
                    found.extend(self._exported(wildcard.files, name, depth - 1, seen))
        return list(dict.fromkeys(found))

    def _enclosing_class(self, enclosing: Optional[Definition], facts: _FileFacts) -> Optional[str]:
        scope = enclosing
        while scope is not None:
            if scope.kind is ChunkKind.CLASS:
                return facts.node_ids[id(scope)]
            scope = scope.parent
        return None

    @staticmethod
    def _go_receiver_type(enclosing: Optional[Definition], receiver: str) -> Optional[str]:
        scope = enclosing
        while scope is not None:
            if scope.receiver_var and scope.receiver_var == receiver:
                return scope.receiver_type
            scope = scope.parent
        return None

    def _bases(self, class_id: str) -> list[str]:
        """Resolved base-class node ids of a class (unresolvable bases are dropped)."""
        if class_id in self._bases_cache:
            return self._bases_cache[class_id]
        self._bases_cache[class_id] = []  # cycle guard
        facts, definition = self.class_defs[class_id]
        resolved: list[str] = []
        for text in base_class_names(facts.spec, definition.signature):
            parts = text.split(".")
            hits: list[str] = []
            if len(parts) == 1:
                hits = self._exported(self._scope_files(facts), parts[0], self.cfg.graph_reexport_depth, set())
                binding = facts.bindings.get(parts[0])
                if not hits and binding and not binding.as_module and binding.target.status == "local" and binding.binding.imported_name not in (None, "default"):
                    hits = self._exported(binding.target.files, binding.binding.imported_name or parts[0], self.cfg.graph_reexport_depth, set())
            else:
                binding = facts.bindings.get(".".join(parts[:-1]))
                if binding and binding.as_module and binding.target.status == "local":
                    hits = self._exported(binding.target.files, parts[-1], self.cfg.graph_reexport_depth, set())
            if len(hits) == 1 and hits[0] in self.class_defs:
                resolved.append(hits[0])
        self._bases_cache[class_id] = resolved
        return resolved

    def _find_member(self, class_id: Optional[str], name: str, *, skip_self: bool = False, _visited: Optional[set[str]] = None) -> list[str]:
        """Member ``name`` of a class, searching textual bases depth-first, left to right."""
        if class_id is None:
            return []
        visited = _visited if _visited is not None else set()
        if class_id in visited:
            return []
        visited.add(class_id)
        if not skip_self:
            own = self.class_members.get(class_id, {}).get(name, [])
            if own:
                return list(own)
        for base in self._bases(class_id):
            hit = self._find_member(base, name, _visited=visited)
            if hit:
                return hit
        return []

    def _member_ref(self, ids: list[str], display: str) -> _Ref:
        return self._ids_ref(ids, display)

    def _ids_ref(self, ids: list[str], display: str) -> _Ref:
        """Exactly one candidate -> resolved node (classes map to their constructor); else unresolved."""
        unique = list(dict.fromkeys(ids))
        if len(unique) != 1:
            return _Ref("unresolved", display)
        node_id = unique[0]
        if node_id in self.class_defs:
            facts, _definition = self.class_defs[node_id]
            ctor_name = facts.spec.constructor_name
            ctor = self.class_members.get(node_id, {}).get(ctor_name, []) if ctor_name else []
            if len(ctor) == 1:
                return _Ref("node", ctor[0])
        return _Ref("node", node_id)


# CLI: ``python -m core.graph_builder PATH``


def _main() -> None:
    parser = argparse.ArgumentParser(description="Build and summarise the code graph of a repository (no indexing).")
    parser.add_argument("source", help="Local directory or git URL")
    parser.add_argument("--top", type=int, default=10, help="How many top-PageRank nodes to list")
    parser.add_argument("--save", type=Path, default=None, help="Optionally write the graph JSON here")
    args = parser.parse_args()

    cfg = get_settings()
    configure_logging(cfg)
    resolved = resolve_source(args.source, cfg)
    discovery = discover_files(resolved.root, cfg)
    graph = GraphBuilder(cfg).build(resolved.root, discovery.files)

    kinds = Counter(d["kind"] for _, d in graph.g.nodes(data=True))
    edges = Counter((d["kind"], d["resolution"]) for _, _, d in graph.g.edges(data=True))
    logger.info("Nodes by kind: %s", dict(kinds))
    logger.info("Edges by (kind, resolution): %s", {f"{k}/{r}": n for (k, r), n in edges.items()})
    logger.info("Call stats: %s", {k: v for k, v in graph.stats.items() if k.startswith("calls")})
    logger.info("Weak components: %d (largest %d); file communities: %d (largest %d)",
                len(graph.metrics.components), len(graph.metrics.components[0]) if graph.metrics.components else 0,
                len(graph.metrics.communities), len(graph.metrics.communities[0]) if graph.metrics.communities else 0)
    for node_id, score in graph.top_nodes(args.top):
        logger.info("  PR %.4f  %s", score, node_id)
    if args.save:
        graph.save(args.save)
        logger.info("Saved graph to %s", args.save)


if __name__ == "__main__":
    _main()