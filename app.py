from __future__ import annotations

import codecs
import html
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, Iterable, Iterator, Optional

import requests
import streamlit as st

from config import get_settings
from core.models import HealthResponse, IndexStatus, QueryResponse

# Small helpers


def esc(value: Any) -> str:
    """HTML/XML-escape any value (quotes included)."""
    return html.escape(str(value), quote=True)


def fmt_ms(ms: float) -> str:
    """``830`` -> ``830 ms``; ``12400`` -> ``12.4 s``; ``135000`` -> ``2m 15s``."""
    if ms < 1000:
        return f"{ms:.0f} ms"
    seconds = ms / 1000.0
    if seconds < 60:
        return f"{seconds:.1f} s"
    return f"{int(seconds // 60)}m {int(seconds % 60):02d}s"


def fmt_tokens(n: int) -> str:
    """``3812`` -> ``3.8k``."""
    return f"{n / 1000:.1f}k" if n >= 1000 else str(n)


_LANG_BY_EXT = {
    ".py": "python", ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".ts": "typescript", ".tsx": "tsx", ".go": "go", ".md": "markdown", ".json": "json",
}


def language_for(path: str) -> str:
    """Syntax-highlighting language for ``st.code`` from a file path."""
    return _LANG_BY_EXT.get(PurePosixPath(path).suffix.lower(), "text")


_CODE_SPAN_RE = re.compile(r"(```|~~~).*?(\1|\Z)|`[^`\n]*`", re.DOTALL)
_MARKER_RE = re.compile(r"(?<![\w)])\[(\d+(?:\s*[,;-]\s*\d+)*\??)\](?!\()")


def emphasize_citations(answer: str) -> str:
    """Make ``[n]`` markers stand out (bold) without touching code. Flagged ``[9?]`` stay visible."""
    parts: list[str] = []
    last = 0
    for span in _CODE_SPAN_RE.finditer(answer):
        parts.append(_MARKER_RE.sub(lambda m: f"**[{m.group(1)}]**", answer[last : span.start()]))
        parts.append(span.group(0))
        last = span.end()
    parts.append(_MARKER_RE.sub(lambda m: f"**[{m.group(1)}]**", answer[last:]))
    return "".join(parts)


# API client (talks to main.py)


class BackendDown(Exception):
    """The API cannot be reached (not running, wrong URL, timeout)."""


class ApiError(Exception):
    """The API answered with an error body ``{"error": {"code", "message", "hint"}}``."""

    def __init__(self, status: int, code: str, message: str, hint: Optional[str] = None, headers: Optional[dict[str, str]] = None) -> None:
        super().__init__(message)
        self.status, self.code, self.message, self.hint = status, code, message, hint
        # HTTP header names are case-insensitive (servers send them lower-case): normalise once.
        self.headers = {k.lower(): v for k, v in (headers or {}).items()}


@dataclass
class SSEEvent:
    """One parsed server-sent event (``kind == "keepalive"`` for comment-only frames)."""

    kind: str
    data: dict[str, Any] = field(default_factory=dict)


def _parse_frame(frame: str) -> Optional[SSEEvent]:
    event, data_lines, comment_only = "message", [], True
    for line in frame.split("\n"):
        if not line:
            continue
        if line.startswith(":"):
            continue
        comment_only = False
        field_name, _, value = line.partition(":")
        value = value[1:] if value.startswith(" ") else value
        if field_name == "event":
            event = value
        elif field_name == "data":
            data_lines.append(value)
    if comment_only:
        return SSEEvent("keepalive") if frame.strip().startswith(":") else None
    raw = "\n".join(data_lines)
    try:
        data = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        data = {"raw": raw}
    return SSEEvent(event, data if isinstance(data, dict) else {"value": data})


def iter_sse(chunks: Iterable[bytes]) -> Iterator[SSEEvent]:
    """Incrementally parse an SSE byte stream (handles frames split across chunks, CRLF, split UTF-8)."""
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    buffer = ""
    for chunk in chunks:
        if not chunk:
            continue
        buffer += decoder.decode(chunk).replace("\r\n", "\n")
        while "\n\n" in buffer:
            frame, buffer = buffer.split("\n\n", 1)
            event = _parse_frame(frame)
            if event is not None:
                yield event


class ApiClient:
    """Thin typed wrapper over the backend's HTTP API."""

    def __init__(self, base_url: str, stream_read_timeout_s: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._stream_read_timeout = stream_read_timeout_s
        self._session = requests.Session()

    def _request(self, method: str, path: str, *, timeout: float = 10.0, **kwargs: Any) -> requests.Response:
        try:
            return self._session.request(method, f"{self.base_url}{path}", timeout=timeout, **kwargs)
        except (requests.ConnectionError, requests.Timeout) as exc:
            raise BackendDown(f"Cannot reach the API at {self.base_url}") from exc

    @staticmethod
    def _raise_for_error(response: requests.Response) -> None:
        if response.status_code < 400:
            return
        try:
            error = response.json()["error"]
            raise ApiError(response.status_code, error["code"], error["message"], error.get("hint"), dict(response.headers))
        except (ValueError, KeyError, TypeError):
            raise ApiError(response.status_code, "http_error", f"HTTP {response.status_code}: {response.text[:200]}") from None

    def health(self) -> HealthResponse:
        response = self._request("GET", "/health", timeout=6.0)
        self._raise_for_error(response)
        return HealthResponse.model_validate(response.json())

    def index_info(self) -> dict[str, Any]:
        response = self._request("GET", "/index", timeout=6.0)
        self._raise_for_error(response)
        return dict(response.json())

    def start_index(self, source: str, force: bool) -> str:
        """Start a job; returns its id. If one is already running, raises ``ApiError(code="index_running")``."""
        response = self._request("POST", "/index", json={"source": source, "force": force})
        self._raise_for_error(response)
        return str(response.json()["job_id"])

    def job(self, job_id: str) -> IndexStatus:
        response = self._request("GET", f"/index/{job_id}", timeout=6.0)
        self._raise_for_error(response)
        return IndexStatus.model_validate(response.json())

    def stream_query(self, payload: dict[str, Any]) -> Iterator[SSEEvent]:
        """Yield SSE events for a question. Closing the generator closes the HTTP connection (stops generation)."""
        try:
            response = self._session.post(
                f"{self.base_url}/query/stream", json=payload, stream=True, timeout=(5.0, self._stream_read_timeout)
            )
        except (requests.ConnectionError, requests.Timeout) as exc:
            raise BackendDown(f"Cannot reach the API at {self.base_url}") from exc
        with response:
            self._raise_for_error(response)
            try:
                yield from iter_sse(response.iter_content(chunk_size=None))
            except (requests.ConnectionError, requests.exceptions.ChunkedEncodingError, requests.Timeout) as exc:
                raise BackendDown("The connection to the API was lost while streaming the answer") from exc


# Styling and HTML builders (pure functions; all dynamic text is escaped)

CSS = """<style>
.rga-hero{padding:22px 26px;border-radius:18px;margin:0 0 14px 0;border:1px solid rgba(124,92,255,.35);background:rgba(124,92,255,.12);background:linear-gradient(120deg,rgba(124,92,255,.20),rgba(0,212,255,.12))}
.rga-title{font-size:1.9rem;font-weight:800;letter-spacing:-.02em;line-height:1.15;margin:0;color:#7c5cff;background:linear-gradient(90deg,#7c5cff,#00b8d9);-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent}
.rga-sub{opacity:.78;margin-top:6px;font-size:.95rem}
.rga-pill{display:inline-block;padding:3px 11px 3px 9px;border-radius:999px;font-size:.78rem;font-weight:600;margin:6px 6px 0 0;border:1px solid rgba(128,128,128,.32);background:rgba(128,128,128,.10)}
.rga-dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:7px;vertical-align:middle;background:#9aa0a6}
.rga-dot.ok{background:#2ecc71;box-shadow:0 0 0 3px rgba(46,204,113,.20)}
.rga-dot.warn{background:#f5a623;box-shadow:0 0 0 3px rgba(245,166,35,.20)}
.rga-dot.bad{background:#ef4444;box-shadow:0 0 0 3px rgba(239,68,68,.20)}
.rga-badge{display:inline-block;padding:3px 11px;border-radius:8px;font-size:.72rem;font-weight:800;letter-spacing:.06em;text-transform:uppercase;color:#fff;margin-right:8px;vertical-align:middle}
.rga-badge.macro{background:#7c5cff}
.rga-badge.micro{background:#0f9d9a}
.rga-chip{display:inline-block;padding:2px 9px;border-radius:7px;font-size:.76rem;margin:3px 6px 3px 0;border:1px solid rgba(128,128,128,.30);background:rgba(128,128,128,.10)}
.rga-chip b{font-weight:700}
.rga-chip.good{border-color:rgba(46,204,113,.55);background:rgba(46,204,113,.12)}
.rga-chip.bad{border-color:rgba(245,166,35,.65);background:rgba(245,166,35,.14)}
.rga-mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
.rga-card{border:1px solid rgba(128,128,128,.28);border-left:4px solid rgba(128,128,128,.55);border-radius:12px;padding:9px 14px;margin:8px 0;background:rgba(128,128,128,.06)}
.rga-card.cited{border-left-color:#2ecc71;background:rgba(46,204,113,.07)}
.rga-idx{display:inline-block;min-width:24px;text-align:center;padding:1px 7px;border-radius:7px;background:#7c5cff;color:#fff;font-weight:800;font-size:.8rem;margin-right:9px}
.rga-card.cited .rga-idx{background:#1fa95b}
.rga-path{font-weight:600;font-size:.86rem}
.rga-node{opacity:.8;font-size:.8rem;margin-top:4px;word-break:break-all}
.rga-state{float:right;font-size:.76rem;font-weight:700;opacity:.9}
.rga-state.yes{color:#1fa95b}
.rga-state.no{opacity:.55}
.rga-flow{margin:7px 0;padding:8px 12px;border-radius:10px;border:1px solid rgba(128,128,128,.25);background:rgba(128,128,128,.06);font-size:.84rem;line-height:1.9}
.rga-flow.uncertain{border-color:rgba(245,166,35,.6);background:rgba(245,166,35,.09)}
.rga-n{display:inline-block;padding:0 7px;border-radius:6px;background:rgba(128,128,128,.18)}
.rga-n.ext{background:rgba(107,91,149,.28)}
.rga-n.unres{background:rgba(245,166,35,.28)}
.rga-arrow{color:#1fa95b;font-weight:800;margin:0 4px}
.rga-arrow.unres{color:#d98a00}
.rga-bar{height:18px;border-radius:9px;overflow:hidden;background:rgba(128,128,128,.16);white-space:nowrap;font-size:0;margin:8px 0 6px 0}
.rga-seg{display:inline-block;height:18px}
.rga-legend{font-size:.78rem}
.rga-sw{display:inline-block;width:10px;height:10px;border-radius:3px;margin:0 5px 0 0;vertical-align:middle}
.rga-step{display:inline-block;margin:3px 12px 3px 0;font-size:.78rem;opacity:.5}
.rga-step.done{color:#1fa95b;opacity:1}
.rga-step.active{color:#7c5cff;font-weight:800;opacity:1;animation:rga-pulse 1.1s ease-in-out infinite}
.rga-empty{text-align:center;padding:40px 28px;margin:18px 0;border:1px dashed rgba(128,128,128,.45);border-radius:18px;background:rgba(128,128,128,.04)}
.rga-empty h3{margin:0 0 8px 0}
.rga-empty .rga-icon{font-size:2.4rem;line-height:1.2}
.rga-empty code{padding:2px 7px;border-radius:6px;background:rgba(128,128,128,.18)}
.rga-think{opacity:.85;font-size:.9rem}
.rga-dots i{display:inline-block;width:6px;height:6px;margin-right:4px;border-radius:50%;background:#7c5cff;animation:rga-bounce 1.2s infinite ease-in-out both}
.rga-dots i:nth-child(2){animation-delay:.18s}
.rga-dots i:nth-child(3){animation-delay:.36s}
@keyframes rga-bounce{0%,80%,100%{transform:scale(.55);opacity:.45}40%{transform:scale(1);opacity:1}}
@keyframes rga-pulse{0%,100%{opacity:.55}50%{opacity:1}}
@keyframes rga-fade{from{opacity:0;transform:translateY(5px)}to{opacity:1;transform:none}}
.rga-card,.rga-flow,.rga-empty{animation:rga-fade .35s ease both}
</style>"""

PIPELINE: list[tuple[str, str]] = [
    ("resolving", "Resolve"), ("discovering", "Scan"), ("hashing", "Hash"), ("chunking", "Chunk (AST)"),
    ("embedding", "Embed"), ("storing", "Store"), ("bm25", "BM25"), ("graph", "Graph"), ("repo_map", "Repo map"),
]


def hero_html() -> str:
    """Header banner."""
    return (
        '<div class="rga-hero"><div class="rga-title">Repo Analyzer</div>'
        '<div class="rga-sub">Ask questions about a codebase &middot; AST-aware chunks &middot; call &amp; import graph '
        "&middot; hybrid retrieval &middot; local LLM</div></div>"
    )


def pill_html(label: str, state: str, detail: str = "") -> str:
    """A status pill. ``state`` is ``ok`` | ``warn`` | ``bad`` | ``idle``."""
    state = state if state in {"ok", "warn", "bad", "idle"} else "idle"
    extra = f" <span style='opacity:.65'>{esc(detail)}</span>" if detail else ""
    return f'<span class="rga-pill"><span class="rga-dot {state}"></span><b>{esc(label)}</b>{extra}</span>'


def pills_html(health: Optional[HealthResponse], backend_up: bool, indexing: bool = False) -> str:
    """Row of status pills (backend, Ollama, models, index, reranker)."""
    if not backend_up or health is None:
        return pill_html("API", "bad", "unreachable")
    demo = health.details.get("mode", "").startswith("demo")
    pills = [pill_html("API", "ok")]
    if demo:
        pills.append(pill_html("Demo mode", "warn", "no Ollama"))
    else:
        pills.append(pill_html("Ollama", "ok" if health.ollama_reachable else "bad"))
        pills.append(pill_html("LLM", "ok" if health.llm_model_available else "bad"))
        pills.append(pill_html("Embeddings", "ok" if health.embed_model_available else "bad"))
    stats = health.index_stats or {}
    if indexing or stats.get("indexing"):
        pills.append(pill_html("Index", "warn", "indexing…"))
    elif health.index_ready:
        pills.append(pill_html("Index", "ok", f"{stats.get('chunks', 0):,} chunks"))
    else:
        pills.append(pill_html("Index", "warn", "none"))
    reranker = health.details.get("reranker", "")
    if reranker.startswith("unavailable"):
        pills.append(pill_html("Reranker", "warn", "unavailable"))
    else:
        pills.append(pill_html("Reranker", "ok" if reranker == "ready" else "idle", reranker or ""))
    return "".join(pills)


def route_badge_html(route: str, reason: str = "") -> str:
    """macro/micro badge with the router's reasoning as tooltip."""
    route = route if route in {"macro", "micro"} else "micro"
    title = f' title="{esc(reason)}"' if reason else ""
    return f'<span class="rga-badge {route}"{title}>{esc(route)}</span>'


def chip_html(label: str, value: str = "", tone: str = "") -> str:
    """Small info chip, optionally ``good``/``bad`` toned."""
    tone_cls = f" {tone}" if tone in {"good", "bad"} else ""
    inner = f"<b>{esc(value)}</b> {esc(label)}" if value else esc(label)
    return f'<span class="rga-chip{tone_cls}">{inner}</span>'


def stepper_html(stage: str, finished: bool = False) -> str:
    """Pipeline stepper: done ✓ / active ● / todo ○."""
    names = [name for name, _ in PIPELINE]
    current = names.index(stage) if stage in names else (len(names) if finished else -1)
    out = []
    for i, (_, label) in enumerate(PIPELINE):
        if i < current or finished:
            out.append(f'<span class="rga-step done">&#10003; {esc(label)}</span>')
        elif i == current:
            out.append(f'<span class="rga-step active">&#9679; {esc(label)}</span>')
        else:
            out.append(f'<span class="rga-step">&#9675; {esc(label)}</span>')
    return "".join(out)


def thinking_html(text: str, elapsed_s: Optional[float] = None) -> str:
    """Animated 'working' indicator."""
    timer = f" &middot; {elapsed_s:.0f}s" if elapsed_s is not None else ""
    return f'<div class="rga-think">{esc(text)} <span class="rga-dots"><i></i><i></i><i></i></span>{timer}</div>'


def empty_state_html(icon: str, title: str, body_html: str) -> str:
    """Centered call-to-action card (``body_html`` must already be safe)."""
    return f'<div class="rga-empty"><div class="rga-icon">{icon}</div><h3>{esc(title)}</h3><div>{body_html}</div></div>'


def citation_card_html(index: int, file_path: str, start: int, end: int, node_id: str, kind: str, cited: bool) -> str:
    """One source card built purely from response metadata."""
    state = '<span class="rga-state yes">&#10003; cited</span>' if cited else '<span class="rga-state no">&#9675; not cited</span>'
    return (
        f'<div class="rga-card{" cited" if cited else ""}">{state}'
        f'<span class="rga-idx">{index}</span><span class="rga-path rga-mono">{esc(file_path)}:{start}-{end}</span> '
        f'<span class="rga-chip">{esc(kind)}</span>'
        f'<div class="rga-node rga-mono">{esc(node_id)}</div></div>'
    )


def _is_file(node_id: str) -> bool:
    """True for repository file ids (``pkg/a.py``, ``app.py``) as opposed to dotted symbol ids."""
    return "/" in node_id or PurePosixPath(node_id).suffix in _LANG_BY_EXT


def _node_class(node_id: str) -> str:
    if node_id.startswith("external::"):
        return "ext"
    if node_id.startswith("unresolved::"):
        return "unres"
    return ""


def display_name(node_id: str, limit: int = 34) -> str:
    """Short label for a node id (last dotted segments, basename for files, marker for placeholders)."""
    if node_id.startswith("external::"):
        text = "ext · " + node_id[len("external::"):]
    elif node_id.startswith("unresolved::"):
        text = "? " + node_id[len("unresolved::"):]
    elif _is_file(node_id):
        text = PurePosixPath(node_id).name
    else:
        text = ".".join(node_id.split(".")[-2:])
    return text if len(text) <= limit else text[: limit - 1] + "…"


def path_flow_html(nodes: list[str], resolutions: list[str], kinds: list[str]) -> str:
    """One graph path as an inline flow ``a → b ⇢ c`` with uncertain edges marked."""
    uncertain = any(r == "unresolved" for r in resolutions)
    parts = [f'<span class="rga-n {_node_class(nodes[0])} rga-mono" title="{esc(nodes[0])}">{esc(display_name(nodes[0]))}</span>']
    for node, resolution, kind in zip(nodes[1:], resolutions, kinds):
        arrow_cls = "rga-arrow unres" if resolution == "unresolved" else "rga-arrow"
        arrow = f"&#8674; possible {esc(kind)}" if resolution == "unresolved" else f"&#8594; {esc(kind)}"
        parts.append(f'<span class="{arrow_cls}">{arrow}</span>')
        parts.append(f'<span class="rga-n {_node_class(node)} rga-mono" title="{esc(node)}">{esc(display_name(node))}</span>')
    return f'<div class="rga-flow{" uncertain" if uncertain else ""}">{"".join(parts)}</div>'


#: (key, label, color) for the timings bar, in pipeline order.
TIMING_SEGMENTS: list[tuple[str, str, str]] = [
    ("route_ms", "route", "#a78bfa"),
    ("retrieve_ms", "retrieve", "#38bdf8"),
    ("rerank_ms", "rerank", "#34d399"),
    ("graph_ms", "graph", "#facc15"),
    ("context_ms", "prompt build", "#fb923c"),
    ("prefill_ms", "model reads prompt", "#f472b6"),
    ("generate_ms", "model writes answer", "#7c5cff"),
]


def timing_values(timings: dict[str, float]) -> list[tuple[str, str, str, float]]:
    """``[(key, label, color, ms)]`` with the LLM time split into prompt reading and answer writing."""
    values = dict(timings)
    first = values.get("llm_first_token_ms")
    llm = values.get("llm_ms")
    if llm is not None and first is not None:
        values["prefill_ms"], values["generate_ms"] = first, max(0.0, llm - first)
    elif llm is not None:
        values["generate_ms"] = llm
    return [(k, label, color, float(values[k])) for k, label, color, in TIMING_SEGMENTS if values.get(k, 0) > 0]


def timings_bar_html(timings: dict[str, float]) -> str:
    """Stacked horizontal bar plus legend chips."""
    segments = timing_values(timings)
    total = sum(ms for *_, ms in segments)
    if total <= 0:
        return ""
    bar = "".join(
        f'<span class="rga-seg" style="width:{max(ms / total * 100, 0.8):.2f}%;background:{color}" title="{esc(label)}: {esc(fmt_ms(ms))}"></span>'
        for _, label, color, ms in segments
    )
    legend = "".join(
        f'<span class="rga-chip"><span class="rga-sw" style="background:{color}"></span>{esc(label)} <b>{esc(fmt_ms(ms))}</b></span>'
        for _, label, color, ms in segments
    )
    return f'<div class="rga-bar">{bar}</div><div class="rga-legend">{legend}</div>'


# Call-graph diagram (inline SVG; no external libraries, works offline)

_NODE_W, _NODE_H, _COL_GAP, _ROW_GAP, _PAD, _LEGEND_H, _TOP = 236, 34, 84, 14, 18, 44, 30
_MAX_DRAWN_NODES = 28


@dataclass
class _Edge:
    source: str
    target: str
    kind: str
    resolution: str


def _collect(paths: list[dict[str, Any]]) -> tuple[list[str], list[_Edge], int]:
    """Unique nodes (order of first appearance, capped) and edges among them; returns hidden node count."""
    nodes: list[str] = []
    edges: dict[tuple[str, str, str], _Edge] = {}
    for path in paths:
        for edge in path["edges"]:
            for node in (edge["source"], edge["target"]):
                if node not in nodes:
                    nodes.append(node)
            edges.setdefault((edge["source"], edge["target"], edge["kind"]), _Edge(edge["source"], edge["target"], edge["kind"], edge["resolution"]))
    hidden = max(0, len(nodes) - _MAX_DRAWN_NODES)
    keep = set(nodes[:_MAX_DRAWN_NODES])
    return nodes[:_MAX_DRAWN_NODES], [e for e in edges.values() if e.source in keep and e.target in keep], hidden


def _layers(nodes: list[str], edges: list[_Edge]) -> dict[str, int]:
    """Longest-path layering after removing back edges found by DFS (so cycles do not loop forever)."""
    adjacency: dict[str, list[str]] = {n: [] for n in nodes}
    for e in edges:
        adjacency[e.source].append(e.target)
    state: dict[str, int] = {}
    back: set[tuple[str, str]] = set()

    def visit(u: str) -> None:
        state[u] = 1
        for v in adjacency[u]:
            if state.get(v) == 1:
                back.add((u, v))
            elif v not in state:
                visit(v)
        state[u] = 2

    for n in nodes:
        if n not in state:
            visit(n)
    dag = [(e.source, e.target) for e in edges if (e.source, e.target) not in back and e.source != e.target]
    layer = {n: 0 for n in nodes}
    for _ in range(len(nodes)):
        changed = False
        for u, v in dag:
            if layer[v] < layer[u] + 1:
                layer[v] = layer[u] + 1
                changed = True
        if not changed:
            break
    return layer


def build_graph_svg(paths: list[dict[str, Any]], retrieved: dict[str, str]) -> tuple[str, int]:
    """SVG diagram of the paths that went into the prompt.

    ``paths`` are ``GraphPath`` dicts; ``retrieved`` maps node ids of the
    retrieved chunks to their kind (they are drawn highlighted). Returns
    ``(svg, hidden_node_count)``; ``svg`` is ``""`` when there is nothing to draw.
    """
    nodes, edges, hidden = _collect(paths)
    if not nodes or not edges:
        return "", 0
    layer = _layers(nodes, edges)
    columns: dict[int, list[str]] = {}
    for n in nodes:
        columns.setdefault(layer[n], []).append(n)
    order = {n: i for i, n in enumerate(nodes)}
    for col in columns.values():
        col.sort(key=lambda n: (n not in retrieved, order[n]))
    for _ in range(2):  # barycenter sweeps to reduce crossings
        pos = {n: i for col in columns.values() for i, n in enumerate(col)}
        for index in sorted(columns):
            if index == 0:
                continue
            columns[index].sort(key=lambda n: (
                sum(pos[e.source] for e in edges if e.target == n and layer[e.source] < index) / max(1, sum(1 for e in edges if e.target == n and layer[e.source] < index)),
                order[n],
            ))
    ncols, nrows = max(columns) + 1, max(len(c) for c in columns.values())
    width = _PAD * 2 + ncols * _NODE_W + (ncols - 1) * _COL_GAP
    body_h = nrows * _NODE_H + (nrows - 1) * _ROW_GAP
    arc_drops = [30 + 6 * abs(layer[e.target] - layer[e.source]) for e in edges if layer[e.target] <= layer[e.source] and e.source != e.target]
    arc_room = (max(arc_drops) + 16) if arc_drops else 0  # back edges bow below the nodes: keep them off the legend
    height = _TOP + _PAD + body_h + arc_room + _LEGEND_H
    coords: dict[str, tuple[float, float]] = {}
    for index, col in columns.items():
        top = _TOP + (body_h - (len(col) * _NODE_H + (len(col) - 1) * _ROW_GAP)) / 2
        for row, n in enumerate(col):
            coords[n] = (_PAD + index * (_NODE_W + _COL_GAP), top + row * (_NODE_H + _ROW_GAP))

    out: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" font-family="ui-monospace,SFMono-Regular,Menlo,Consolas,monospace">',
        '<defs>'
        '<linearGradient id="gAcc" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#7c5cff"/><stop offset="1" stop-color="#4f7cff"/></linearGradient>'
        '<marker id="aRes" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#1fa95b"/></marker>'
        '<marker id="aUnr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#d98a00"/></marker>'
        "</defs>",
    ]
    for e in edges:
        (x1, y1), (x2, y2) = coords[e.source], coords[e.target]
        unresolved = e.resolution == "unresolved"
        color, marker = ("#d98a00", "aUnr") if unresolved else ("#1fa95b", "aRes")
        dash = ' stroke-dasharray="6 4"' if unresolved else (' stroke-dasharray="2 3"' if e.kind == "imports" else "")
        if layer[e.target] > layer[e.source]:
            sx, sy, tx, ty = x1 + _NODE_W, y1 + _NODE_H / 2, x2, y2 + _NODE_H / 2
            dx = max(36.0, (tx - sx) / 2)
            d = f"M{sx:.1f},{sy:.1f} C{sx + dx:.1f},{sy:.1f} {tx - dx:.1f},{ty:.1f} {tx:.1f},{ty:.1f}"
        elif e.source == e.target:  # self call (recursion): small loop above the node's right end
            sx, sy, tx, ty = x1 + _NODE_W - 46, y1, x1 + _NODE_W - 16, y1
            d = f"M{sx:.1f},{sy:.1f} C{sx:.1f},{sy - 26:.1f} {tx:.1f},{ty - 26:.1f} {tx:.1f},{ty:.1f}"
        else:  # back edge or same-column edge: arc below the nodes
            sx, sy, tx, ty = x1 + _NODE_W / 2, y1 + _NODE_H, x2 + _NODE_W / 2, y2 + _NODE_H
            drop = 30 + 6 * abs(layer[e.target] - layer[e.source])
            d = f"M{sx:.1f},{sy:.1f} C{sx + 40:.1f},{sy + drop:.1f} {tx - 40:.1f},{ty + drop:.1f} {tx:.1f},{ty:.1f}"
        out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.8"{dash} marker-end="url(#{marker})" opacity="0.9"><title>{esc(e.source)} → {esc(e.target)} ({esc(e.kind)}, {esc(e.resolution)})</title></path>')

    for n in nodes:
        x, y = coords[n]
        klass = _node_class(n)
        if klass == "unres":
            fill, stroke, text, extra = "#fff3d6", "#d98a00", "#7a4e00", ' stroke-dasharray="5 3"'
        elif klass == "ext":
            fill, stroke, text, extra = "#6b5b95", "#5a4b82", "#ffffff", ""
        elif n in retrieved:
            fill, stroke, text, extra = "url(#gAcc)", "#5b43d6", "#ffffff", ""
        elif _is_file(n):
            fill, stroke, text, extra = "#2f7f79", "#26665f", "#ffffff", ""
        else:
            fill, stroke, text, extra = "#3b4a63", "#2e3b50", "#ffffff", ""
        label = display_name(n, 31)
        out.append(
            f'<g><title>{esc(n)}</title><rect x="{x:.1f}" y="{y:.1f}" width="{_NODE_W}" height="{_NODE_H}" rx="9" ry="9" fill="{fill}" stroke="{stroke}" stroke-width="1.4"{extra}/>'
            f'<text x="{x + 12:.1f}" y="{y + _NODE_H / 2 + 4:.1f}" font-size="12" font-weight="600" fill="{text}">{esc(label)}</text></g>'
        )

    ly = height - _LEGEND_H + 14
    items = [("url(#gAcc)", "retrieved chunk"), ("#3b4a63", "related symbol"), ("#2f7f79", "file"), ("#6b5b95", "external"), ("#fff3d6", "unresolved")]
    lx = _PAD
    for fill, label in items:
        stroke = ' stroke="#d98a00" stroke-dasharray="3 2"' if fill == "#fff3d6" else ""
        out.append(f'<rect x="{lx}" y="{ly}" width="12" height="12" rx="3" fill="{fill}"{stroke}/><text x="{lx + 18}" y="{ly + 10}" font-size="11" fill="#8a8f98">{esc(label)}</text>')
        lx += 22 + len(label) * 6.6
    out.append(f'<path d="M{lx + 6},{ly + 6} L{lx + 40},{ly + 6}" stroke="#1fa95b" stroke-width="2" marker-end="url(#aRes)"/><text x="{lx + 48}" y="{ly + 10}" font-size="11" fill="#8a8f98">resolved</text>')
    lx += 112
    out.append(f'<path d="M{lx},{ly + 6} L{lx + 34},{ly + 6}" stroke="#d98a00" stroke-width="2" stroke-dasharray="6 4" marker-end="url(#aUnr)"/><text x="{lx + 42}" y="{ly + 10}" font-size="11" fill="#8a8f98">unresolved / uncertain</text>')
    out.append("</svg>")
    return "".join(out), hidden


def export_markdown(history: list[dict[str, Any]], repo: str = "") -> str:
    """The conversation as Markdown (questions, answers, sources)."""
    lines = [f"# Repo Analyzer conversation{f' - {repo}' if repo else ''}", ""]
    for message in history:
        if message["role"] == "user":
            lines += [f"## Q: {message['content']}", ""]
            continue
        lines += [message.get("answer") or "_(no answer)_", ""]
        response = message.get("response")
        if response:
            lines.append(f"_Route: {response['route']}_")
            for c in response.get("citations", []):
                mark = "x" if c["cited"] else " "
                lines.append(f"- [{mark}] [{c['index']}] `{c['file_path']}:{c['start_line']}-{c['end_line']}` {c['node_id']}")
            lines.append("")
    return "\n".join(lines)


# Streamlit page

SUGGESTIONS = [
    "How is this repository organized?",
    "What are the main components and how do they interact?",
    "Where does the program start, and what happens first?",
    "Which functions are the most central, and what calls them?",
]


def _client() -> "ApiClient":
    """A fresh API client for this script run.

    Streamlit re-executes this file on every rerun, so classes defined here
    (``ApiClient``, ``BackendDown``, ...) are *new objects each run*. A client
    cached in ``st.session_state`` would raise the previous run's
    ``BackendDown``, which this run's ``except BackendDown`` would not catch.
    Only plain data (dicts, strings, numbers) may live in ``session_state``.
    """
    cfg = get_settings()
    url = st.session_state.get("api_url") or cfg.api_base_url
    return ApiClient(url, stream_read_timeout_s=max(30.0, cfg.sse_keepalive_s * 4))


def _show_api_error(error: ApiError) -> None:
    st.error(f"**{error.code}** — {error.message}")
    if error.hint:
        st.caption(f"💡 {error.hint}")


def render_job(client: "ApiClient") -> None:
    """Live indexing panel (fragment, polled while a job is active)."""
    job_id = st.session_state.get("job_id")
    if not job_id:
        return
    try:
        status = client.job(job_id)
    except ApiError as exc:
        st.session_state.job_id = None
        _show_api_error(exc)
        return
    except BackendDown:
        st.warning("Lost contact with the API while indexing…")
        return
    if status.status in ("queued", "running"):
        label = dict(PIPELINE).get(status.stage, status.stage.title())
        st.progress(min(max(status.progress, 0.0), 1.0), text=f"{label} — {status.progress * 100:.0f}%")
        st.html(stepper_html(status.stage))
        return
    st.session_state.job_id = None
    st.session_state.job_result = status.model_dump(mode="json")
    st.rerun()


def render_job_result() -> None:
    """Summary of the last finished indexing job (sidebar)."""
    result = st.session_state.get("job_result")
    if not result:
        return
    if result["status"] == "failed":
        st.error(f"Indexing failed: {result['error']}")
        return
    counts, details = result["counts"], result.get("details", {})
    if details.get("up_to_date"):
        st.success("Index already up to date — nothing changed.")
    else:
        mode = "full rebuild" if details.get("full_rebuild") else "incremental update"
        st.success(
            f"Indexed ({mode}): **+{counts['added']}** added · **~{counts['updated']}** updated · "
            f"**−{counts['removed']}** removed · {counts['unchanged']} unchanged"
        )
        if details.get("rebuild_reason") and details.get("full_rebuild"):
            st.caption(f"Reason: {details['rebuild_reason']}")
        if details.get("chunks_embedded") is not None:
            st.caption(f"Embedded {details['chunks_embedded']} chunks, reused {details.get('chunks_reused', 0)}.")
    for warning in result.get("warnings", [])[:5]:
        st.caption(f"⚠️ {warning}")


def render_sidebar(client: "ApiClient", backend_up: bool, info: dict[str, Any], health: Optional[HealthResponse], job_active: bool) -> dict[str, Any]:
    """Sidebar; returns the retrieval settings chosen by the user."""
    with st.sidebar:
        st.markdown("### 📦 Repository")
        source = st.text_input("Git URL or local path", key="source", placeholder="https://github.com/org/repo  or  /path/to/repo", label_visibility="collapsed")
        force = st.checkbox("Force full rebuild", key="force", help="Ignore the incremental cache and re-embed everything.")
        if st.button("⚡ Index repository", type="primary", width="stretch", disabled=not backend_up or not source.strip() or job_active):
            try:
                st.session_state.job_id = client.start_index(source.strip(), force)
                st.session_state.job_result = None
                st.rerun()
            except ApiError as exc:
                if exc.code == "index_running" and exc.headers.get("x-active-job-id"):
                    st.session_state.job_id = exc.headers["x-active-job-id"]
                    st.rerun()
                _show_api_error(exc)
            except BackendDown:
                st.error("API unreachable.")

        runner = st.fragment(render_job, run_every=0.7 if job_active else None)
        runner(client)
        if not job_active:
            render_job_result()

        st.markdown("### 📊 Index")
        if info.get("indexed"):
            with st.container(border=True):
                st.markdown(f"**{info.get('name', '')}**" + (f" · `{str(info['commit'])[:8]}`" if info.get("commit") else ""))
                c1, c2 = st.columns(2)
                c1.metric("Files", f"{info.get('files', 0):,}")
                c2.metric("Chunks", f"{info.get('chunks', 0):,}")
                c3, c4 = st.columns(2)
                c3.metric("Graph nodes", f"{info.get('nodes', 0):,}")
                c4.metric("Graph edges", f"{info.get('edges', 0):,}")
                st.caption(f"Embeddings: {info.get('embed_model', '?')} · updated {info.get('updated_at', '?')}")
        else:
            st.caption("No index yet. Enter a repository above and press **Index repository**.")

        st.markdown("### ⚙️ Retrieval")
        top_k = st.slider("Code chunks in context (top-k)", 1, 12, 5, help="More chunks = more context but slower answers on CPU.")
        hops = st.segmented_control("Call-graph hops", [1, 2], default=1, selection_mode="single", help="How far to expand from the retrieved chunks along calls/imports.") or 1
        rerank_state = (health.details.get("reranker", "") if health else "")
        use_reranker = st.toggle("Rerank with FlashRank", value=True, help="Cross-encoder rerank of the top ~20 candidates. Trained on text, not code — compare with it off.")
        if use_reranker and rerank_state.startswith("unavailable"):
            st.caption("⚠️ Reranker unavailable (run `scripts/setup_models.sh` while online). Queries fall back to the fused order.")

        with st.expander("Connection"):
            st.text_input("API URL", key="api_url", value=get_settings().api_base_url)
            st.caption("Start the backend with `python main.py` (one worker).")
        history = st.session_state.get("history", [])
        c_a, c_b = st.columns(2)
        if c_a.button("🧹 Clear chat", width="stretch", disabled=not history):
            st.session_state.history = []
            st.rerun()
        c_b.download_button("⬇ Export", export_markdown(history, str(info.get("name", ""))), file_name="conversation.md", mime="text/markdown", width="stretch", disabled=not history)
    return {"top_k": int(top_k), "hops": int(hops), "use_reranker": bool(use_reranker)}


def status_bar(client: "ApiClient") -> None:
    """Header status pills (fragment: refreshed every 10 s; reruns the app when readiness flips)."""
    try:
        health, up = client.health(), True
        health.index_stats = health.index_stats or {}
    except (BackendDown, ApiError):
        health, up = None, False
    st.html(pills_html(health, up, bool(st.session_state.get("job_id"))))
    signature = (up, bool(health and health.index_ready))
    previous = st.session_state.get("_status_signature")
    st.session_state._status_signature = signature
    if previous is not None and previous != signature:
        st.rerun()


def render_details(response: QueryResponse, uid: int) -> None:
    """The "Citations & Call Graph" expander for one answer."""
    cited_count = sum(1 for c in response.citations if c.cited)
    with st.expander(f"Citations & Call Graph — {cited_count}/{len(response.citations)} sources cited · {len(response.graph_paths)} graph paths", expanded=False):
        tab_sources, tab_graph, tab_perf = st.tabs(["📎 Sources", "🕸️ Call graph", "⏱️ Timings & budget"])
        with tab_sources:
            if not response.citations:
                st.caption("No sources were used for this answer.")
            show_all = st.toggle("Show previews of uncited sources too", value=False, key=f"all_{uid}") if any(not c.cited for c in response.citations) else False
            for c in response.citations:
                st.html(citation_card_html(c.index, c.file_path, c.start_line, c.end_line, c.node_id, c.kind.value, c.cited))
                if c.snippet and (c.cited or show_all):
                    st.code(c.snippet, language=language_for(c.file_path), wrap_lines=False)
            if response.invalid_citations:
                st.warning(f"The model referenced source numbers that do not exist: {response.invalid_citations}. They are marked with “?” in the answer.")
        with tab_graph:
            if not response.graph_paths:
                st.caption("No call-graph paths for this answer." + (" Architecture questions are answered from the repo map, not from graph expansion." if response.route.value == "macro" else ""))
            else:
                paths = [p.model_dump(mode="json") for p in response.graph_paths]
                retrieved = {c.node_id: c.kind.value for c in response.citations}
                svg, hidden = build_graph_svg(paths, retrieved)
                if svg:
                    st.image(svg, width="stretch")
                    if hidden:
                        st.caption(f"{hidden} more nodes are in the prompt but not drawn.")
                unresolved = sum(1 for p in response.graph_paths if not p.is_fully_resolved)
                st.markdown(f"**{len(response.graph_paths)} paths** went into the prompt" + (f" — **{unresolved}** contain uncertain (unresolved) edges the model was told to treat carefully." if unresolved else " — all edges resolved."))
                for p in response.graph_paths:
                    st.html(path_flow_html(list(p.nodes), [e.resolution.value for e in p.edges], [e.kind.value for e in p.edges]))
        with tab_perf:
            bar = timings_bar_html(response.timings)
            total = response.timings.get("total_ms")
            if total is not None:
                st.markdown(f"**Total {fmt_ms(total)}**")
            if bar:
                st.html(bar)
            usage = response.usage
            if usage:
                parts = [chip_html("estimated prompt", fmt_tokens(usage["est_prompt_tokens"])) if "est_prompt_tokens" in usage else ""]
                if "prompt_tokens" in usage:
                    over = usage.get("est_prompt_tokens", 0) and usage["prompt_tokens"] > usage["est_prompt_tokens"]
                    parts.append(chip_html("prompt (Ollama)", fmt_tokens(usage["prompt_tokens"]), "bad" if over else "good"))
                if "completion_tokens" in usage:
                    parts.append(chip_html("generated", fmt_tokens(usage["completion_tokens"])))
                st.html("".join(parts))
            if response.dropped_context:
                st.markdown(f"**Left out to fit the context window ({len(response.dropped_context)}):**")
                for item in response.dropped_context[:12]:
                    st.caption(f"• {item.kind.value}: `{item.identifier[:90]}` (~{item.est_tokens} tokens) — {item.reason}")


def render_meta(response: QueryResponse) -> None:
    """Badge row under an answer."""
    cited = sum(1 for c in response.citations if c.cited)
    chips = [route_badge_html(response.route.value, response.route_reason)]
    total = response.timings.get("total_ms")
    if total is not None:
        chips.append(chip_html("total", fmt_ms(total)))
    if response.citations:
        chips.append(chip_html("sources cited", f"{cited}/{len(response.citations)}", "good" if cited else "bad"))
    if response.graph_paths:
        unresolved = sum(1 for p in response.graph_paths if not p.is_fully_resolved)
        chips.append(chip_html("graph paths", str(len(response.graph_paths)), "bad" if unresolved else ""))
    st.html("".join(chips))
    for warning in response.warnings:
        st.caption(f"⚠️ {warning}")


def render_history(history: list[dict[str, Any]]) -> None:
    """Replay the conversation."""
    for message in history:
        if message["role"] == "user":
            with st.chat_message("user"):
                st.markdown(message["content"])
            continue
        with st.chat_message("assistant", avatar="🧭"):
            if message.get("error"):
                _show_api_error(ApiError(0, message["error"]["code"], message["error"]["message"], message["error"].get("hint")))
            elif message.get("stopped"):
                st.caption("⏹ Generation stopped.")
            else:
                response = QueryResponse.model_validate(message["response"])
                render_meta(response)
                st.markdown(emphasize_citations(response.answer))
                render_details(response, message["uid"])


def stream_answer(client: "ApiClient", payload: dict[str, Any]) -> dict[str, Any]:
    """Run one query with live streaming into the page; returns the assistant message dict."""
    uid = st.session_state.get("_uid", 0) + 1
    st.session_state._uid = uid
    message: dict[str, Any] = {"role": "assistant", "uid": uid, "question": payload["question"]}
    with st.chat_message("assistant", avatar="🧭"):
        badge, status, body = st.empty(), st.empty(), st.empty()
        status.html(thinking_html("Routing your question"))
        started, text, first_token = time.time(), "", False
        try:
            for event in client.stream_query(payload):
                if event.kind == "route":
                    badge.html(route_badge_html(event.data["route"], "; ".join(event.data.get("reasons", [])) or event.data.get("method", "")))
                    status.html(thinking_html("Reading the retrieved code — prompt processing can take a while on CPU", time.time() - started))
                elif event.kind == "keepalive" and not first_token:
                    status.html(thinking_html("Still reading the retrieved code", time.time() - started))
                elif event.kind == "token":
                    if not first_token:
                        first_token = True
                        status.empty()
                    text += event.data.get("text", "")
                    body.markdown(text + " ▌")
                elif event.kind == "final":
                    message["response"] = event.data
                    message["answer"] = event.data.get("answer", text)
                elif event.kind == "error":
                    message["error"] = {"code": event.data.get("kind", "error"), "message": event.data.get("message", "Unknown error"), "hint": "Check that Ollama is running (see the status pills above)."}
        except ApiError as exc:
            message["error"] = {"code": exc.code, "message": exc.message, "hint": exc.hint}
        except BackendDown as exc:
            message["error"] = {"code": "backend_down", "message": str(exc), "hint": "Start the API with `python main.py`."}
        if "response" not in message and "error" not in message:
            message["error"] = {"code": "stream_ended", "message": "The answer stream ended without a result.", "hint": "Check the API log; try again."}
        status.empty()
        badge.empty()
        body.empty()
    return message


def main() -> None:
    """Streamlit entry point."""
    st.set_page_config(page_title="Repo Analyzer", page_icon="🧭", layout="wide", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("job_id", None)

    client = _client()
    try:
        health: Optional[HealthResponse] = client.health()
        info = client.index_info()
        backend_up = True
    except BackendDown:
        health, info, backend_up = None, {}, False
    except ApiError as exc:
        health, info, backend_up = None, {}, False
        _show_api_error(exc)

    if backend_up and info.get("active_job_id") and not st.session_state.job_id:
        st.session_state.job_id = info["active_job_id"]  # attach to a job started elsewhere / before a reload
    job_active = bool(st.session_state.job_id)

    # A previous run that was stopped mid-answer leaves this flag behind.
    if st.session_state.pop("in_flight", False):
        st.session_state.history.append({"role": "assistant", "stopped": True, "uid": st.session_state.get("_uid", 0) + 1})

    settings = render_sidebar(client, backend_up, info, health, job_active)

    st.html(hero_html())
    st.fragment(status_bar, run_every=10)(client)

    ready = backend_up and bool(health and health.index_ready) and not job_active
    if not backend_up:
        st.html(empty_state_html("🔌", "Can't reach the API", (
            f"The UI could not connect to <code>{esc(client.base_url)}</code>.<br/>Start the backend in another terminal:<br/><br/>"
            "<code>python main.py</code><br/><br/>No Ollama yet? Try <code>RAG_DEMO_MODE=true python main.py</code> (placeholder answers)."
        )))
        if st.button("↻ Retry connection"):
            st.rerun()
    elif job_active:
        st.html(empty_state_html("⚙️", "Indexing in progress", "Parsing, embedding and building the call graph. Questions unlock when it finishes — progress is in the sidebar."))
    elif not ready:
        problem = (health.details.get("index") if health else "") or ""
        st.html(empty_state_html("📦", "Index a repository to get started", (
            "1. Paste a git URL or a local folder in the sidebar<br/>2. Press <b>Index repository</b> (first run downloads nothing but embeds every chunk)<br/>"
            "3. Ask about architecture, flows, or specific functions"
            + (f"<br/><br/><i>Index status: {esc(problem)}</i>" if problem else "")
        )))

    render_history(st.session_state.history)

    queued = st.session_state.pop("queued_question", None)
    if ready and not st.session_state.history and not queued:
        st.markdown("**Try asking:**")
        columns = st.columns(2)
        for i, suggestion in enumerate(SUGGESTIONS):
            if columns[i % 2].button(suggestion, key=f"sg_{i}", width="stretch"):
                st.session_state.queued_question = suggestion
                st.rerun()

    prompt = st.chat_input("Ask about the code…" if ready else "Index a repository first", disabled=not ready, submit_mode="stop")
    question = (prompt or queued or "").strip()
    if question and ready:
        with st.chat_message("user"):
            st.markdown(question)
        st.session_state.history.append({"role": "user", "content": question})
        st.session_state.in_flight = True
        message = stream_answer(client, {"question": question, **settings})
        st.session_state.in_flight = False
        st.session_state.history.append(message)
        st.rerun()  # replay through render_history so streamed and stored answers look identical


if __name__ == "__main__":  # `streamlit run app.py` and AppTest both execute the script as __main__
    main()