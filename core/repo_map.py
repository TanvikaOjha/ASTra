from __future__ import annotations

import argparse
import logging
import os
import posixpath
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Collection, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

from config import Settings, configure_logging, get_settings
from core.graph_builder import CodeGraph, GraphBuilder
from core.ingestor import SourceFile, discover_files, resolve_source
from core.models import ChunkKind, EdgeKind, GraphNodeKind, Resolution, Route

logger = logging.getLogger(__name__)

_MAP_FORMAT_VERSION = 1
_README_RE = re.compile(r"^readme(\.(md|markdown|rst|txt))?$", re.IGNORECASE)
_BADGE_LINE_RE = re.compile(r"^\s*(\[!\[|!\[|<img|<a\s)", re.IGNORECASE)
_LICENSE_WORDS = ("copyright", "licensed", "license", "spdx", "all rights reserved", "eslint", "@ts-", "use strict", "go:build", "+build", "nolint")
_CONVENTIONAL_ENTRY_FILES = frozenset(
    {"__main__.py", "main.py", "manage.py", "cli.py", "app.py", "server.py", "main.go", "main.js", "main.ts", "index.js", "index.ts", "server.js", "server.ts", "app.js", "app.ts"}
)


# Models


class MapRef(BaseModel):
    """A pointer to real code, used to build citations. Hashable."""

    model_config = ConfigDict(frozen=True)

    file_path: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    node_id: Optional[str] = None
    #: ``MODULE`` for whole-file/README references.
    kind: ChunkKind = ChunkKind.MODULE


class SymbolSummary(BaseModel):
    """A class/function/method in the map."""

    node_id: str
    name: str
    kind: str  # "class" | "function" | "method"
    file_path: str
    start_line: int
    end_line: int
    pagerank: float = 0.0
    #: For classes: number of defined members.
    member_count: int = 0
    signature: str = ""

    def ref(self) -> MapRef:
        """Reference for citations."""
        chunk_kind = {"class": ChunkKind.CLASS, "method": ChunkKind.METHOD}.get(self.kind, ChunkKind.FUNCTION)
        return MapRef(
            file_path=self.file_path,
            start_line=max(1, self.start_line),
            end_line=max(self.start_line, self.end_line, 1),
            node_id=self.node_id,
            kind=chunk_kind,
        )


class FileSummary(BaseModel):
    """Per-file summary built without an LLM."""

    path: str
    language: str
    line_count: int
    summary_line: str = ""
    symbols: list[SymbolSummary] = Field(default_factory=list)
    total_symbols: int = 0
    #: Sum of PageRank over the file's nodes (used to choose which files to show).
    score: float = 0.0


class CommunitySummary(BaseModel):
    """A group of files that import/call each other more than the rest."""

    label: str
    size: int
    files: list[str]
    top_symbols: list[SymbolSummary] = Field(default_factory=list)


class EntryPoint(BaseModel):
    """Heuristic entry point."""

    file_path: str
    node_id: Optional[str] = None
    reason: str
    start_line: int = 1
    end_line: int = 1


class RepoMap(BaseModel):
    """Everything the macro route needs, serialisable to JSON."""

    version: int = _MAP_FORMAT_VERSION
    name: str
    commit: Optional[str] = None
    languages: dict[str, int] = Field(default_factory=dict)
    file_count: int = 0
    line_count: int = 0
    tree: str = ""
    readme_path: Optional[str] = None
    readme_excerpt: str = ""
    readme_lines: int = 0
    files: list[FileSummary] = Field(default_factory=list)
    top_symbols: list[SymbolSummary] = Field(default_factory=list)
    communities: list[CommunitySummary] = Field(default_factory=list)
    singleton_file_count: int = 0
    import_edges: list[tuple[str, str]] = Field(default_factory=list)
    entry_points: list[EntryPoint] = Field(default_factory=list)
    #: True if file discovery hit ``max_source_files`` (the map covers a subset).
    discovery_truncated: bool = False

    # ---- persistence ---------------------------------------------------- #

    def save(self, path: Path) -> None:
        """Write JSON atomically."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(self.model_dump_json(), encoding="utf-8")
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path) -> "RepoMap":
        """Load a map written by ``save``."""
        loaded = cls.model_validate_json(path.read_text(encoding="utf-8"))
        if loaded.version != _MAP_FORMAT_VERSION:
            raise ValueError(f"Unsupported repo map version {loaded.version}; re-index the repository.")
        return loaded

    # ---- rendering -------------------------------------------------------- #

    def sections(self, question: Optional[str] = None, settings: Optional[Settings] = None) -> list["MapSection"]:
        """Sections in priority order (lower first). ``question`` may promote relevant ones."""
        cfg = settings or get_settings()
        built = [
            self._overview_section(),
            self._entry_section(),
            self._readme_section(),
            self._tree_section(),
            self._communities_section(),
            self._symbols_section(cfg),
            self._files_section(cfg),
            self._imports_section(cfg),
        ]
        sections = [s for s in built if s is not None and s.lines]
        if question:
            for section in sections:
                pattern = _SECTION_BOOSTS.get(section.name)
                if pattern is not None and pattern.search(question):
                    # promote, but never ahead of the (tiny, always useful) overview at priority 0
                    section.priority = max(_BOOST_FLOOR, section.priority - _BOOST)
        sections.sort(key=lambda s: (s.priority, s.name))
        return sections

    def render(self, max_tokens: int, question: Optional[str] = None, settings: Optional[Settings] = None) -> tuple[str, list[str]]:
        """Greedy plain-text rendering within ``max_tokens``; returns ``(text, dropped_descriptions)``.

        Convenience for the CLI and tests. The ContextBuilder does its own,
        numbered, budgeting from ``sections()``.
        """
        cfg = settings or get_settings()
        return render_sections(self.sections(question, cfg), max_tokens, cfg)

    def _overview_section(self) -> "MapSection":
        langs = ", ".join(f"{lang} ({n} files)" for lang, n in sorted(self.languages.items(), key=lambda kv: -kv[1]))
        lines = [MapLine(f"Repository: {self.name}" + (f" (commit {self.commit[:8]})" if self.commit else ""))]
        lines.append(MapLine(f"Indexed source files: {self.file_count} ({self.line_count} lines). Languages: {langs or 'none'}."))
        if self.discovery_truncated:
            lines.append(MapLine("Note: the repository exceeded the file limit; only the shallowest files were indexed."))
        return MapSection("overview", 0, "Overview", lines)

    def _entry_section(self) -> Optional["MapSection"]:
        if not self.entry_points:
            return None
        lines = []
        for ep in self.entry_points:
            ref = MapRef(file_path=ep.file_path, start_line=max(1, ep.start_line), end_line=max(1, ep.end_line), node_id=ep.node_id,
                         kind=ChunkKind.FUNCTION if ep.node_id and ep.node_id != ep.file_path else ChunkKind.MODULE)
            lines.append(MapLine(f"{ep.node_id or ep.file_path} ({ep.file_path}) - {ep.reason}", ref))
        return MapSection("entry_points", 1, "Likely entry points (heuristic)", lines)

    def _readme_section(self) -> Optional["MapSection"]:
        if not self.readme_excerpt or not self.readme_path:
            return None
        ref = MapRef(file_path=self.readme_path, start_line=1, end_line=max(1, self.readme_lines))
        return MapSection("readme", 2, f"README excerpt ({self.readme_path})", [MapLine(self.readme_excerpt, ref)])

    def _tree_section(self) -> Optional["MapSection"]:
        if not self.tree:
            return None
        return MapSection("tree", 3, "Directory tree (indexed source files only)", [MapLine(line) for line in self.tree.splitlines()])

    def _communities_section(self) -> Optional["MapSection"]:
        if not self.communities:
            return None
        lines: list[MapLine] = []
        for index, group in enumerate(self.communities, start=1):
            shown = ", ".join(group.files)
            more = f", +{group.size - len(group.files)} more" if group.size > len(group.files) else ""
            lines.append(MapLine(f"Group {index} [{group.label}] - {_files(group.size)}: {shown}{more}"))
            for sym in group.top_symbols:
                lines.append(MapLine(f"  key {sym.kind}: {sym.node_id} ({sym.file_path}:{sym.start_line}-{sym.end_line})", sym.ref()))
        if self.singleton_file_count:
            lines.append(MapLine(f"({self.singleton_file_count} further files have no import/call links to other files.)"))
        return MapSection("communities", 4, "Module groups (files that import/call each other most)", lines)

    def _symbols_section(self, cfg: Settings) -> Optional["MapSection"]:
        if not self.top_symbols:
            return None
        lines = [
            MapLine((f"{sym.kind} {sym.node_id} ({sym.file_path}:{sym.start_line}-{sym.end_line})" + (f" - {sym.signature}" if sym.signature else "")), sym.ref())
            for sym in self.top_symbols[: cfg.repo_map_top_k_nodes]
        ]
        return MapSection("top_symbols", 5, "Most central symbols (PageRank over resolved calls/imports)", lines)

    def _files_section(self, cfg: Settings) -> Optional["MapSection"]:
        ranked = sorted(self.files, key=lambda f: (-f.score, f.path))[: cfg.repo_map_max_files_in_summary]
        if not ranked:
            return None
        lines = []
        for f in ranked:
            names = ", ".join(
                f"{s.name}[{s.member_count} members]" if s.kind == "class" and s.member_count else s.name for s in f.symbols
            )
            extra = f", +{f.total_symbols - len(f.symbols)} more" if f.total_symbols > len(f.symbols) else ""
            doc = f' - "{f.summary_line.rstrip(".")}"' if f.summary_line else ""
            lines.append(MapLine(f"{f.path} ({f.language}, {f.line_count} lines){doc} | symbols: {names or 'none'}{extra}",
                                 MapRef(file_path=f.path, start_line=1, end_line=max(1, f.line_count))))
        return MapSection("files", 6, "Files (most central first)", lines)

    def _imports_section(self, cfg: Settings) -> Optional["MapSection"]:
        if not self.import_edges:
            return None
        score = {f.path: f.score for f in self.files}
        outgoing: dict[str, list[str]] = defaultdict(list)
        for src, dst in self.import_edges:
            outgoing[src].append(dst)
        top = sorted(outgoing, key=lambda p: (-score.get(p, 0.0), p))[: cfg.repo_map_import_graph_max_files]
        lines = [MapLine(f"{src} imports: {', '.join(sorted(outgoing[src]))}") for src in top]
        return MapSection("imports", 7, "File-level import graph (resolved local imports only)", lines)


# Sections (render side)

_BOOST = 3.5
_BOOST_FLOOR = 0.5
_SECTION_BOOSTS: dict[str, re.Pattern[str]] = {
    "entry_points": re.compile(r"entry|start|launch|boot|\bmain\b|\brun\b", re.IGNORECASE),
    "tree": re.compile(r"structure|layout|director|folder|organi[sz]", re.IGNORECASE),
    "communities": re.compile(r"modul|component|group|subsystem|layer|package|architecture|organi[sz]", re.IGNORECASE),
    "top_symbols": re.compile(r"important|central|core|key|critical|main", re.IGNORECASE),
    "files": re.compile(r"\bfiles?\b|each module|responsib", re.IGNORECASE),
    "imports": re.compile(r"import|depend|interact|relationship|coupl|talk to", re.IGNORECASE),
    "readme": re.compile(r"readme|purpose|about|what does (this|the)|install|usage", re.IGNORECASE),
}


@dataclass
class MapLine:
    """One line of a section; ``ref`` makes it citable."""

    text: str
    ref: Optional[MapRef] = None


@dataclass
class MapSection:
    """A titled group of lines with a priority (lower = kept first when truncating)."""

    name: str
    priority: float
    title: str
    lines: list[MapLine] = field(default_factory=list)

    def render(self, number_for: Optional[Callable[[MapRef], int]] = None, max_lines: Optional[int] = None) -> str:
        """Render as text. If ``number_for`` is given, cited lines are prefixed ``[n]``."""
        chosen = self.lines if max_lines is None else self.lines[:max_lines]
        body = []
        for line in chosen:
            if line.ref is not None and number_for is not None:
                body.append(f"[{number_for(line.ref)}] {line.text}")
            else:
                body.append(line.text)
        return f"## {self.title}\n" + "\n".join(body)

    def est_tokens(self, settings: Optional[Settings] = None) -> int:
        """Estimated tokens of the unnumbered rendering."""
        return (settings or get_settings()).estimate_tokens(self.render())


def render_sections(sections: Sequence[MapSection], max_tokens: int, settings: Optional[Settings] = None) -> tuple[str, list[str]]:
    """Fit sections into ``max_tokens``: whole sections first, then a truncated prefix of one."""
    cfg = settings or get_settings()
    parts: list[str] = []
    dropped: list[str] = []
    used = 0
    for section in sections:
        text = section.render()
        cost = cfg.estimate_tokens(text) + 1
        if used + cost <= max_tokens:
            parts.append(text)
            used += cost
            continue
        kept = 0
        for count in range(len(section.lines) - 1, 0, -1):
            text = section.render(max_lines=count) + f"\n... ({len(section.lines) - count} more lines omitted)"
            cost = cfg.estimate_tokens(text) + 1
            if used + cost <= max_tokens:
                parts.append(text)
                used += cost
                kept = count
                break
        dropped.append(f"{section.name}: kept {kept}/{len(section.lines)} lines")
    return "\n\n".join(parts), dropped


# Building the map


@dataclass
class _Dir:
    dirs: dict[str, "_Dir"] = field(default_factory=dict)
    files: list[str] = field(default_factory=list)
    total: int = 0


def _build_dir_tree(paths: Sequence[str]) -> _Dir:
    root = _Dir()
    for path in sorted(paths):
        parts = path.split("/")
        node = root
        node.total += 1
        for part in parts[:-1]:
            node = node.dirs.setdefault(part, _Dir())
            node.total += 1
        node.files.append(parts[-1])
    return root


def _files(n: int) -> str:
    return f"{n} file" if n == 1 else f"{n} files"


def render_tree(name: str, paths: Sequence[str], max_depth: int, max_entries: int) -> str:
    """Directory tree of ``paths``, expanded to ``max_depth`` (deeper dirs show a file count)."""
    root = _build_dir_tree(paths)
    lines = [f"{name}/ ({_files(root.total)})"]

    def walk(node: _Dir, depth: int, indent: str) -> None:
        entries: list[tuple[str, Optional[_Dir]]] = [(d, sub) for d, sub in sorted(node.dirs.items())]
        entries += [(f, None) for f in sorted(node.files)]
        for entry_name, sub in entries[:max_entries]:
            if sub is None:
                lines.append(f"{indent}{entry_name}")
            elif depth + 1 < max_depth:
                lines.append(f"{indent}{entry_name}/ ({_files(sub.total)})")
                walk(sub, depth + 1, indent + "  ")
            else:
                lines.append(f"{indent}{entry_name}/ ({_files(sub.total)}, not expanded)")
        if len(entries) > max_entries:
            lines.append(f"{indent}... (+{len(entries) - max_entries} more entries)")

    walk(root, 0, "  ")
    return "\n".join(lines)


def _read_readme(root: Path, cfg: Settings) -> tuple[Optional[str], str, int]:
    """Return ``(relative_path, excerpt, excerpt_line_count)`` for the root README, if any."""
    try:
        candidates = sorted(e.name for e in os.scandir(root) if e.is_file() and _README_RE.match(e.name))
    except OSError:
        return None, "", 0
    if not candidates or cfg.readme_excerpt_chars == 0:
        return None, "", 0
    candidates.sort(key=lambda n: (0 if n.lower().endswith((".md", ".markdown")) else 1, n))
    name = candidates[0]
    try:
        with (root / name).open("r", encoding="utf-8", errors="replace") as handle:
            raw = handle.read(cfg.readme_excerpt_chars * 3)
    except OSError:
        return None, "", 0
    kept: list[str] = []
    size = 0
    blank_run = 0
    consumed = 0  # original README lines covered by the excerpt (badges/blank runs included)
    for line in raw.splitlines():
        if size + len(line) + 1 > cfg.readme_excerpt_chars:
            kept.append("... (README truncated)")
            break
        consumed += 1
        if _BADGE_LINE_RE.match(line):
            continue
        blank_run = blank_run + 1 if not line.strip() else 0
        if blank_run > 1:
            continue
        kept.append(line.rstrip())
        size += len(line) + 1
    excerpt = "\n".join(kept).strip()
    return name, excerpt, max(1, consumed)


_PY_DOCSTRING_RE = re.compile(r"""\A(?:\s*#[^\n]*\n|\s*\n)*\s*[rRuU]?(\"\"\"|''')(.*?)\1""", re.DOTALL)


def summary_line(head: str, language: str, max_chars: int) -> str:
    """First meaningful line of a file's leading docstring/comment (``""`` if none).

    Python: module docstring, else the leading ``#`` comments. Others: the leading
    ``//`` or ``/* */`` comment.
    Lines that look like license headers or tool pragmas are skipped.
    """
    candidates: list[str] = []
    if language == "python":
        match = _PY_DOCSTRING_RE.match(head)
        if match:
            candidates = [ln.strip() for ln in match.group(2).splitlines()]
        else:  # no docstring: fall back to the leading ``#`` comment block
            for raw in head.splitlines():
                stripped = raw.strip()
                if not stripped or stripped.startswith("#!"):
                    continue
                if not stripped.startswith("#"):
                    break
                candidates.append(stripped.lstrip("#").strip())
    else:
        for raw in head.splitlines():
            stripped = raw.strip()
            if not stripped or stripped.startswith("#!"):
                continue
            if stripped.startswith(("//", "/*", "*")):
                cleaned = re.sub(r"^(/\*+|\*+/|\*+|//+)\s?", "", stripped)
                cleaned = re.sub(r"\s*\*+/\s*$", "", cleaned).strip()
                if cleaned:
                    candidates.append(cleaned)
                if stripped.endswith("*/") and candidates:
                    break
                continue
            break
    for line in candidates:
        if line and not any(word in line.lower() for word in _LICENSE_WORDS):
            return line if len(line) <= max_chars else line[: max_chars - 3] + "..."
    return ""


def known_symbols_from_graph(graph: CodeGraph) -> frozenset[str]:
    """Simple names of classes/functions plus file stems; used by the router."""
    names: set[str] = set()
    for _, data in graph.g.nodes(data=True):
        if data["kind"] in (GraphNodeKind.CLASS.value, GraphNodeKind.FUNCTION.value):
            names.add(data["name"])
        elif data["kind"] == GraphNodeKind.FILE.value:
            names.add(posixpath.splitext(data["name"])[0])
    return frozenset(n for n in names if len(n) >= 3)


def _symbol_from_node(graph: CodeGraph, node_id: str, pagerank: dict[str, float]) -> SymbolSummary:
    data = graph.g.nodes[node_id]
    kind = "class" if data["kind"] == GraphNodeKind.CLASS.value else ("method" if data.get("is_method") else "function")
    members = sum(1 for _, _, d in graph.g.out_edges(node_id, data=True) if d["kind"] == EdgeKind.DEFINES.value) if kind == "class" else 0
    return SymbolSummary(
        node_id=node_id,
        name=data["name"],
        kind=kind,
        file_path=data["file_path"],
        start_line=data["start_line"] or 1,
        end_line=data["end_line"] or data["start_line"] or 1,
        pagerank=round(pagerank.get(node_id, 0.0), 6),
        member_count=members,
        signature=(data.get("signature") or "")[:120],
    )


def _community_label(files: Sequence[str]) -> str:
    """Describe where a community's files live.

    One directory -> ``pkg/``. Otherwise the directory distribution at the
    first depth that distinguishes them, e.g. ``networkx/utils (28), networkx/algorithms (20), +3 other dirs``.
    """
    dirs = [f.split("/")[:-1] for f in files]
    max_depth = max((len(d) for d in dirs), default=0)
    if max_depth == 0:
        return "(repository root)"
    chosen = max_depth
    for depth in range(1, max_depth + 1):
        if len({tuple(d[:depth]) for d in dirs}) > 1:
            chosen = depth
            break
    counts = Counter("/".join(d[:chosen]) or "(root)" for d in dirs)
    ranked = counts.most_common()
    if len(ranked) == 1:
        return ranked[0][0] + "/"
    shown = ", ".join(f"{name}/ ({n})" for name, n in ranked[:3])
    return shown + (f", +{len(ranked) - 3} other dirs" if len(ranked) > 3 else "")


def is_test_path(path: str) -> bool:
    """Heuristic: does ``path`` look like a test file?"""
    lowered = path.lower()
    name = posixpath.basename(lowered)
    parts = lowered.split("/")[:-1]
    return (
        any(p in ("test", "tests", "__tests__", "testing") for p in parts)
        or name.startswith("test_")
        or name.endswith(("_test.py", "_test.go", ".test.ts", ".test.js", ".test.tsx", ".test.jsx", ".spec.ts", ".spec.js"))
    )


def _find_entry_points(graph: CodeGraph, cfg: Settings) -> list[EntryPoint]:
    found: dict[str, EntryPoint] = {}
    imported = {dst for _, dst in graph.file_import_edges()}
    for node_id, data in graph.g.nodes(data=True):
        file_path = data.get("file_path")
        if not file_path or is_test_path(file_path):
            continue
        if data["kind"] == GraphNodeKind.FUNCTION.value and data["name"] == "main" and not data.get("is_method"):
            found.setdefault(file_path, EntryPoint(file_path=file_path, node_id=node_id, reason="function named main",
                                                   start_line=data["start_line"] or 1, end_line=data["end_line"] or 1))
    for node_id, data in graph.g.nodes(data=True):
        if data["kind"] != GraphNodeKind.FILE.value or node_id in found or is_test_path(node_id):
            continue
        if data["name"] in _CONVENTIONAL_ENTRY_FILES:
            found[node_id] = EntryPoint(file_path=node_id, node_id=node_id, reason="conventional entry file name",
                                        start_line=1, end_line=data["end_line"] or 1)
            continue
        runs_local_code = any(
            d["kind"] == EdgeKind.CALLS.value and d["resolution"] == Resolution.RESOLVED.value and not graph.is_placeholder(v)
            for _, v, d in graph.g.out_edges(node_id, data=True)
        )
        if runs_local_code and node_id not in imported:
            found[node_id] = EntryPoint(file_path=node_id, node_id=node_id,
                                        reason="module-level calls into the repo; not imported by other files",
                                        start_line=1, end_line=data["end_line"] or 1)
    pagerank_by_file: Counter[str] = Counter()
    for node_id, score in graph.metrics.pagerank.items():
        file_path = graph.g.nodes[node_id].get("file_path")
        if file_path:
            pagerank_by_file[file_path] += score
    ranked = sorted(found.values(), key=lambda e: (-pagerank_by_file[e.file_path], e.file_path))
    return ranked[: cfg.repo_map_max_entry_points]


def build_repo_map(
    root: Path,
    files: Sequence[SourceFile],
    graph: CodeGraph,
    settings: Optional[Settings] = None,
    *,
    name: Optional[str] = None,
    commit: Optional[str] = None,
    discovery_truncated: bool = False,
) -> RepoMap:
    """Build the repo map from discovered files and the code graph (no LLM)."""
    cfg = settings or get_settings()
    pagerank = graph.metrics.pagerank
    file_scores: Counter[str] = Counter()
    for node_id, score in pagerank.items():
        file_path = graph.g.nodes[node_id].get("file_path")
        if file_path:
            file_scores[file_path] += score

    summaries: list[FileSummary] = []
    languages: Counter[str] = Counter()
    total_lines = 0
    for source_file in files:
        node = graph.g.nodes.get(source_file.rel_path)
        if node is None:
            continue
        languages[source_file.language] += 1
        lines = node.get("end_line") or 1
        total_lines += lines
        try:
            with source_file.abs_path.open("r", encoding="utf-8", errors="replace") as handle:
                head = handle.read(cfg.repo_map_head_bytes)
        except OSError:
            head = ""
        children = [v for _, v, d in graph.g.out_edges(source_file.rel_path, data=True) if d["kind"] == EdgeKind.DEFINES.value]
        children.sort(key=lambda c: (-pagerank.get(c, 0.0), graph.g.nodes[c].get("start_line") or 0))
        summaries.append(
            FileSummary(
                path=source_file.rel_path,
                language=source_file.language,
                line_count=lines,
                summary_line=summary_line(head, source_file.language, cfg.repo_map_summary_line_max_chars),
                symbols=[_symbol_from_node(graph, c, pagerank) for c in children[: cfg.repo_map_symbols_per_file]],
                total_symbols=len(children),
                score=round(file_scores.get(source_file.rel_path, 0.0), 6),
            )
        )

    readme_path, excerpt, readme_lines = _read_readme(root, cfg)
    top_symbols = [
        _symbol_from_node(graph, node_id, pagerank)
        for node_id, _ in graph.top_nodes(cfg.repo_map_top_k_nodes, [GraphNodeKind.CLASS, GraphNodeKind.FUNCTION])
    ]

    communities: list[CommunitySummary] = []
    singletons = 0
    for group in graph.metrics.communities:
        if len(group) < 2:
            singletons += 1
            continue
        if len(communities) >= cfg.repo_map_max_communities:
            continue
        members = set(group)
        symbol_ids = sorted(
            (n for n in pagerank if graph.g.nodes[n].get("file_path") in members
             and graph.g.nodes[n]["kind"] in (GraphNodeKind.CLASS.value, GraphNodeKind.FUNCTION.value)),
            key=lambda n: (-pagerank[n], n),
        )[:3]
        ranked_files = sorted(group, key=lambda f: (is_test_path(f), -file_scores.get(f, 0.0), f))
        communities.append(
            CommunitySummary(
                label=_community_label(group),
                size=len(group),
                files=ranked_files[: cfg.repo_map_files_per_community],
                top_symbols=[_symbol_from_node(graph, n, pagerank) for n in symbol_ids],
            )
        )

    repo_name = name or root.name
    return RepoMap(
        name=repo_name,
        commit=commit,
        languages=dict(languages),
        file_count=len(summaries),
        line_count=total_lines,
        tree=render_tree(repo_name, [f.path for f in summaries], cfg.repo_map_tree_depth, cfg.repo_map_tree_max_entries),
        readme_path=readme_path,
        readme_excerpt=excerpt,
        readme_lines=readme_lines,
        files=summaries,
        top_symbols=top_symbols,
        communities=communities,
        singleton_file_count=singletons,
        import_edges=sorted(set(graph.file_import_edges())),
        entry_points=_find_entry_points(graph, cfg),
        discovery_truncated=discovery_truncated,
    )


# Router

_STRONG = 2  # weight of strong evidence
_WEAK = 1
_MICRO_CAP = 6  # keeps a long list of identifiers from drowning out everything
_MACRO_NOUN = r"(?:repo|repository|project|codebase|code\s?base|app|application|library|package|system|code|program)"

_MACRO_STRONG = [re.compile(p, re.IGNORECASE) for p in (
    r"\barchitecture\b", r"\bhigh[- ]level\b", r"\boverview\b", r"\bbig picture\b",
    r"\b(main|major|key|core|primary)\s+(components?|modules?|parts|subsystems?|packages?)\b",
    r"\b(project|repo|repository|code|codebase|directory|folder|source)\s+(structure|layout|organi[sz]ation)\b",
    rf"\bhow\s+is\s+(this|the)\s+{_MACRO_NOUN}\s+(structured|organi[sz]ed|laid out|put together|built|designed|architected)\b",
    rf"\bwhat\s+(does|is)\s+(this|the)\s+{_MACRO_NOUN}\s+(do|for|about)\b",
    rf"\bwhat\s+is\s+(this|the)\s+{_MACRO_NOUN}\s*[?.!]*$",
    rf"\bpurpose\s+of\s+(this|the)\s+{_MACRO_NOUN}\b",
    rf"\b(summari[sz]e|explain|describe|walk\s+me\s+through)\s+(this|the)\s+{_MACRO_NOUN}\b",
    r"\b(where|how)\s+(does|do|is)\s+(the|this)\s+(program|app|application|project|server|service|system|code)\s+(start|begin|bootstrap|launch|run)",
    r"\bwhat\s+(languages?|frameworks?|technologies|libraries)\b",
    r"\btech(nology)?\s+stack\b", r"\boverall\s+(design|structure|flow|architecture)\b", r"\bsystem\s+design\b",
)]
_MACRO_WEAK = [re.compile(p, re.IGNORECASE) for p in (
    r"\bstructur(e|ed)\b", r"\borgani[sz]ed\b", r"\blayout\b", r"\bmodules\b", r"\bcomponents\b", r"\bpackages\b",
    r"\bsubsystems?\b", r"\blayers?\b", r"\bdesign\b", r"\boverall\b", r"\bdependencies between\b",
    r"\bdepend on each other\b", r"\binteract\b", r"\binteracts\b", r"\bcommunicate\b", r"\bresponsibilit(y|ies)\b",
    r"\bentry\s*points?\b", r"\bdirector(y|ies)\b", r"\bfolders?\b", r"\bwhat\s+modules\b",
)]
_MICRO_PHRASES = [re.compile(p, re.IGNORECASE) for p in (
    r"\bwhere\s+(is|does|do)\b", r"\bwho\s+calls\b", r"\bcalled\s+by\b", r"\bcallers?\s+of\b", r"\bcallees?\b",
    r"\bwhat\s+calls\b", r"\breturn(s|ed)?\b", r"\bparameters?\b", r"\barguments?\b", r"\bdefined\b",
    r"\bimplementation\s+of\b", r"\btrace\b", r"\btraceback\b", r"\bstack\s+trace\b", r"\bline\s+\d+\b",
    r"\bbug\b", r"\bexceptions?\b", r"\braises?\b", r"\bwhy\s+does\b",
)]
_BACKTICK_RE = re.compile(r"`([^`\n]+)`")
_PATH_RE = re.compile(r"(?<![\w/])(?:[\w.\-]+/)+[\w.\-]+\.\w{1,5}\b|\b[\w\-]+\.(?:py|js|jsx|ts|tsx|go|mjs|cjs)\b")
_CALL_RE = re.compile(r"\b([A-Za-z_][\w.]*)\(")
_SNAKE_RE = re.compile(r"\b[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+\b|\b_[A-Za-z]\w*\b|\b__\w+__\b")
_CAMEL_RE = re.compile(r"\b[a-z]+(?:[A-Z][a-z0-9]+)+\b|\b(?:[A-Z][a-z0-9]+){2,}\b|\b[A-Z][a-z0-9]+[A-Z]{2,}\b|\b[A-Za-z]+[A-Z][A-Za-z0-9]*[a-z0-9]\b")
_DOTTED_RE = re.compile(r"\b[A-Za-z_]\w+(?:\.[A-Za-z_]\w+)+\b")
_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
_KIND_WORDS = r"(?:class|function|method|struct|interface|type|decorator|variable|attribute|module|file)"
_NAME_THEN_KIND_RE = re.compile(rf"\b([A-Za-z_]\w+)\s+{_KIND_WORDS}\b")
_KIND_THEN_NAME_RE = re.compile(rf"\b{_KIND_WORDS}\s+([A-Za-z_]\w+)\b")
_ENGLISH_SHAPED = frozenset({"the", "and", "how", "what", "where", "does", "this", "that", "with", "from", "into", "code", "file", "files", "main", "app", "run", "get", "set", "use", "work", "works"})

ROUTER_PROMPT = (
    "Classify the question about a code repository.\n"
    "Answer 'macro' if it asks about overall architecture, project structure, purpose, main components, "
    "or how parts of the whole project relate.\n"
    "Answer 'micro' if it asks about a specific function, class, file, identifier, code path, or behaviour.\n"
    "Reply with exactly one word: macro or micro.\n\nQuestion: {question}\nAnswer:"
)


def build_router_prompt(question: str) -> str:
    """Prompt for the optional LLM fallback (the caller sends it to the local model)."""
    return ROUTER_PROMPT.format(question=question.strip())


def parse_router_answer(text: str) -> Optional[Route]:
    """Parse the LLM fallback reply; ``None`` if it is neither ``macro`` nor ``micro``."""
    match = re.search(r"\b(macro|micro)\b", text.lower())
    return Route(match.group(1)) if match else None


@dataclass
class RouteDecision:
    """The router's verdict with the evidence behind it (for logs/UI tooltips)."""

    route: Route
    method: str  # "heuristic" | "heuristic-default" | "heuristic-tiebreak" | "llm"
    macro_score: int
    micro_score: int
    ambiguous: bool
    reasons: list[str] = field(default_factory=list)


class QueryRouter:
  

    def __init__(
        self,
        settings: Optional[Settings] = None,
        llm_classifier: Optional[Callable[[str], Optional[Route]]] = None,
    ) -> None:
        self._cfg = settings or get_settings()
        self._llm = llm_classifier

    def route(self, question: str, known_symbols: Optional[Collection[str]] = None) -> RouteDecision:
        """Classify ``question``. ``known_symbols`` (see ``known_symbols_from_graph``) sharpens micro detection."""
        macro, macro_reasons = self._macro_score(question)
        micro, micro_reasons = self._micro_score(question, known_symbols or ())
        reasons = [f"macro: {r}" for r in macro_reasons] + [f"micro: {r}" for r in micro_reasons]

        if macro == 0 and micro > 0:
            return RouteDecision(Route.MICRO, "heuristic", macro, micro, False, reasons)
        if macro == 0:  # no evidence either way: the heuristics have nothing to say
            verdict = self._ask_llm(question)
            if verdict is not None:
                return RouteDecision(verdict, "llm", macro, micro, True, ["no heuristic evidence; LLM fallback"])
            return RouteDecision(Route.MICRO, "heuristic-default", macro, micro, False, ["no evidence; default micro"])
        if macro >= _STRONG and macro > micro:
            return RouteDecision(Route.MACRO, "heuristic", macro, micro, False, reasons)
        if micro >= _STRONG and micro > macro:
            return RouteDecision(Route.MICRO, "heuristic", macro, micro, False, reasons)

        verdict = self._ask_llm(question)
        if verdict is not None:
            return RouteDecision(verdict, "llm", macro, micro, True, reasons)
        route = Route.MACRO if macro > micro else Route.MICRO
        return RouteDecision(route, "heuristic-tiebreak", macro, micro, True, reasons)

    def _ask_llm(self, question: str) -> Optional[Route]:
        """Consult the optional classifier; any failure means "no opinion"."""
        if not (self._cfg.use_llm_router_fallback and self._llm is not None):
            return None
        try:
            return self._llm(question)
        except Exception as exc:  # noqa: BLE001 - a flaky classifier must not break querying
            logger.warning("LLM router fallback failed (%s); using the heuristic result", exc)
            return None

    @staticmethod
    def _macro_score(question: str) -> tuple[int, list[str]]:
        score, reasons = 0, []
        for pattern in _MACRO_STRONG:
            match = pattern.search(question)
            if match:
                score += _STRONG
                reasons.append(f"'{match.group(0).strip()}' (+{_STRONG})")
        for pattern in _MACRO_WEAK:
            match = pattern.search(question)
            if match:
                score += _WEAK
                reasons.append(f"'{match.group(0).strip()}' (+{_WEAK})")
        return score, reasons

    @staticmethod
    def _micro_score(question: str, known: Collection[str]) -> tuple[int, list[str]]:
        score, reasons = 0, []
        seen: set[str] = set()

        def add(token: str, weight: int, why: str) -> None:
            nonlocal score
            if token not in seen and score < _MICRO_CAP:
                seen.add(token)
                score = min(_MICRO_CAP, score + weight)
                reasons.append(f"{why} '{token}' (+{weight})")

        for match in _BACKTICK_RE.finditer(question):
            add(match.group(1).strip(), _STRONG, "backticked")
        for match in _PATH_RE.finditer(question):
            add(match.group(0), _STRONG, "file path")
        for match in _CALL_RE.finditer(question):
            add(match.group(1), _STRONG, "call syntax")
        for match in _SNAKE_RE.finditer(question):
            add(match.group(0), _STRONG, "snake_case/dunder")
        for pattern in (_NAME_THEN_KIND_RE, _KIND_THEN_NAME_RE):  # "the Store class", "function shout"
            for match in pattern.finditer(question):
                if match.group(1) in known:
                    add(match.group(1), _STRONG, "named code entity")
        for match in _CAMEL_RE.finditer(question):
            token = match.group(0)
            add(token, _STRONG if token in known else _WEAK, "known CamelCase" if token in known else "CamelCase")
        for match in _DOTTED_RE.finditer(question):
            token = match.group(0)
            parts = token.split(".")
            add(token, _STRONG if any(p in known for p in parts) else _WEAK, "dotted name")
        for match in _WORD_RE.finditer(question):
            token = match.group(0)
            if token in known and token.lower() not in _ENGLISH_SHAPED and token not in seen:
                add(token, _WEAK, "known symbol")
        for pattern in _MICRO_PHRASES:
            found = pattern.search(question)
            if found:
                add(found.group(0), _WEAK, "phrase")
        return score, reasons


# CLI: ``python -m core.repo_map [PATH] [--budget N] [--route "question"]``


def _main() -> None:
    parser = argparse.ArgumentParser(description="Build and print the repo map of a repository, or test the router.")
    parser.add_argument("source", nargs="?", help="Local directory or git URL (omit with --route for a router-only test)")
    parser.add_argument("--budget", type=int, default=1500, help="Token budget for the printed map")
    parser.add_argument("--question", default=None, help="Promote map sections relevant to this question")
    parser.add_argument("--route", action="append", default=[], help="Question to classify (repeatable)")
    parser.add_argument("--save", type=Path, default=None, help="Write the repo map JSON here")
    args = parser.parse_args()

    cfg = get_settings()
    configure_logging(cfg)
    known: Optional[frozenset[str]] = None
    repo_map: Optional[RepoMap] = None
    if args.source:
        resolved = resolve_source(args.source, cfg)
        discovery = discover_files(resolved.root, cfg)
        graph = GraphBuilder(cfg).build(resolved.root, discovery.files)
        repo_map = build_repo_map(resolved.root, discovery.files, graph, cfg, name=resolved.name,
                                  commit=resolved.commit, discovery_truncated=discovery.truncated)
        known = known_symbols_from_graph(graph)
        text, dropped = repo_map.render(args.budget, args.question, cfg)
        logger.info("Repo map (~%d tokens budget):\n%s", args.budget, text)
        if dropped:
            logger.info("Truncated sections: %s", dropped)
        if args.save:
            repo_map.save(args.save)
            logger.info("Saved repo map to %s", args.save)
    router = QueryRouter(cfg)
    for question in args.route:
        decision = router.route(question, known)
        logger.info("%-6s (%s, macro=%d micro=%d%s) <- %s", decision.route.value, decision.method, decision.macro_score,
                    decision.micro_score, ", ambiguous" if decision.ambiguous else "", question)


if __name__ == "__main__":
    _main()