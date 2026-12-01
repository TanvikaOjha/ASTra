from __future__ import annotations

import argparse
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Optional, Sequence

from pydantic import BaseModel

from config import Settings, configure_logging, get_settings
from core.models import (
    Chunk,
    ChunkKind,
    Citation,
    ContextItemKind,
    DroppedItem,
    GraphPath,
    Resolution,
    Route,
    ScoredChunk,
)
from core.repo_map import MapRef, MapSection, RepoMap

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a code analysis assistant. Answer using ONLY the numbered code snippets and the call-graph paths "
    "provided. Trace execution paths step by step. Cite snippets by their number, like [2]; do not invent file "
    "paths or line numbers. Graph edges marked 'unresolved' are uncertain; say so when relying on them. If the "
    "context is insufficient, say what is missing instead of guessing."
)

#: Appended for the macro route, where the context is a generated summary, not source code.
MACRO_SYSTEM_SUFFIX = (
    " For this question the context is an automatically generated repository map (file tree, README excerpt, "
    "module groups, central symbols, file summaries, import graph), not full source code; say so when a question "
    "needs details it does not contain."
)

_NO_SNIPPETS = "(no code snippets were retrieved)"
_WORST_CASE_NUMBER = "[99]"
_PATH_ANNOTATION_TOKENS = 2  # " [99]" is 5 chars ~ 2 tokens under the estimator


# Result types


class SourceRef(BaseModel):
    """A numbered source in the prompt; the basis of a citation."""

    index: int
    file_path: str
    start_line: int
    end_line: int
    node_id: str
    kind: ChunkKind
    chunk_id: Optional[str] = None
    #: Short preview shown in the citation panel (chunk text; ``None`` for map references).
    snippet: Optional[str] = None


@dataclass
class ContextResult:
    """The assembled prompt plus everything needed to build the response metadata."""

    route: Route
    system_prompt: str
    user_prompt: str
    sources: list[SourceRef] = field(default_factory=list)
    graph_paths: list[GraphPath] = field(default_factory=list)
    dropped: list[DroppedItem] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    #: Estimated tokens of system + user prompt + template overhead.
    est_prompt_tokens: int = 0
    #: ``num_ctx - generation_reserve``: the ceiling ``est_prompt_tokens`` must stay under.
    prompt_limit_tokens: int = 0

    def messages(self) -> list[dict[str, str]]:
        """Chat messages for Ollama."""
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": self.user_prompt},
        ]


# Small helpers


def _fence(text: str) -> str:
    """A backtick fence longer than any backtick run inside ``text`` (min 3)."""
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    return "`" * max(3, longest + 1)


def render_path(path: GraphPath, numbers: Mapping[str, list[int]]) -> str:
    """One graph path as a line: nodes joined by labelled edges; uncertain edges say so.

    ``numbers`` maps node ids to the snippet numbers that contain them; a
    matching node is followed by ``[n]`` so the model can connect path and snippet.
    """

    def name(node_id: str) -> str:
        nums = numbers.get(node_id)
        return f"{node_id} [{','.join(str(n) for n in nums)}]" if nums else node_id

    parts = [name(path.nodes[0])]
    for edge, node in zip(path.edges, path.nodes[1:]):
        label = edge.kind.value
        if edge.resolution is Resolution.UNRESOLVED:
            label = f"possible {label}, unresolved"
        parts.append(f" --{label}--> {name(node)}")
    return "- " + "".join(parts)


class _Numbering:
    """Assigns ``[n]`` numbers to references on first use; can be copied for trial renders."""

    def __init__(self) -> None:
        self.by_ref: dict[MapRef, int] = {}

    def __call__(self, ref: MapRef) -> int:
        return self.by_ref.setdefault(ref, len(self.by_ref) + 1)

    def copy(self) -> "_Numbering":
        clone = _Numbering()
        clone.by_ref = dict(self.by_ref)
        return clone


# ContextBuilder


class ContextBuilder:
    """Builds budgeted, numbered prompts for the micro and macro routes."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self._cfg = settings or get_settings()
        used = self._cfg.estimate_tokens(SYSTEM_PROMPT + MACRO_SYSTEM_SUFFIX)
        if used > self._cfg.system_prompt_reserve_tokens:
            raise ValueError(
                f"System prompt needs ~{used} tokens but system_prompt_reserve_tokens is "
                f"{self._cfg.system_prompt_reserve_tokens}"
            )

    # ---- shared pieces ---------------------------------------------------------- #

    def _est(self, text: str) -> int:
        return self._cfg.estimate_tokens(text)

    def _fit_question(self, question: str, warnings: list[str]) -> str:
        question = question.strip()
        limit_chars = int(self._cfg.max_question_tokens * self._cfg.chars_per_token)
        if len(question) > limit_chars:
            warnings.append(f"question truncated from {len(question)} to {limit_chars} characters")
            question = question[:limit_chars].rstrip() + " ..."
        return question

    def _finish(self, result: ContextResult) -> ContextResult:
        cfg = self._cfg
        result.est_prompt_tokens = self._est(result.system_prompt) + self._est(result.user_prompt) + cfg.prompt_overhead_tokens
        result.prompt_limit_tokens = cfg.num_ctx - cfg.generation_reserve_tokens
        if result.est_prompt_tokens > result.prompt_limit_tokens:  # defensive: should be impossible by construction
            msg = f"prompt estimate {result.est_prompt_tokens} exceeds limit {result.prompt_limit_tokens}"
            logger.error(msg)
            result.warnings.append(msg)
        for item in result.dropped:
            logger.info("Dropped %s %s (~%d tokens): %s", item.kind.value, item.identifier, item.est_tokens, item.reason)
        logger.info(
            "Context (%s): %d sources, %d paths, %d dropped, ~%d/%d tokens",
            result.route.value, len(result.sources), len(result.graph_paths), len(result.dropped),
            result.est_prompt_tokens, result.prompt_limit_tokens,
        )
        return result

    # ---- micro route --------------------------------------------------------------- #

    def build_micro(
        self,
        question: str,
        chunks: Sequence[ScoredChunk | Chunk],
        paths: Sequence[GraphPath] = (),
    ) -> ContextResult:
        """Prompt from ranked chunks and graph paths (1-hop paths should precede 2-hop; hop count decides priority)."""
        cfg = self._cfg
        warnings: list[str] = []
        dropped: list[DroppedItem] = []
        question = self._fit_question(question, warnings)

        unique: dict[str, Chunk] = {}
        for item in chunks:
            chunk = item.chunk if isinstance(item, ScoredChunk) else item
            unique.setdefault(chunk.chunk_id, chunk)
        ranked = list(unique.values())

        path_list = list(paths)
        # Worst case for the fixed text: the paths heading is present and the "no snippets" placeholder is used.
        template_tokens = cfg.prompt_overhead_tokens + self._est(
            self._micro_prompt(_NO_SNIPPETS, "x" if path_list else "", question)
        )
        room = max(0, cfg.prompt_budget_tokens - template_tokens)

        snippet_cost = {c.chunk_id: self._est(self._snippet_block(_WORST_CASE_NUMBER, c)) + 1 for c in ranked}
        path_cost = [
            self._est(render_path(p, {})) + 1 + _PATH_ANNOTATION_TOKENS * len(p.nodes) for p in path_list
        ]
        graph_cap = int(cfg.graph_budget_fraction * room)
        graph_reserved = min(sum(path_cost), graph_cap)
        snippet_budget = room - graph_reserved

        # 1. snippets, best first; skip what does not fit, keep trying smaller ones
        selected: list[Chunk] = []
        used = 0
        for chunk in ranked:
            cost = snippet_cost[chunk.chunk_id]
            if used + cost <= snippet_budget:
                selected.append(chunk)
                used += cost
            else:
                dropped.append(DroppedItem(
                    kind=ContextItemKind.SNIPPET, identifier=chunk.chunk_id, est_tokens=cost,
                    reason=f"over snippet budget ({cost} needed, {max(0, snippet_budget - used)} left)",
                ))
        sources = [self._source_for(i, c) for i, c in enumerate(selected, start=1)]

        # 2. paths: 1-hop before 2-hop, using whatever the snippets left
        remaining = room - used
        order = sorted(range(len(path_list)), key=lambda i: (path_list[i].hops, i))
        chosen_idx: list[int] = []
        for i in order:
            if path_cost[i] <= remaining:
                chosen_idx.append(i)
                remaining -= path_cost[i]
            else:
                kind = ContextItemKind.PATH_1HOP if path_list[i].hops == 1 else ContextItemKind.PATH_2HOP
                dropped.append(DroppedItem(
                    kind=kind, identifier=path_list[i].describe(), est_tokens=path_cost[i],
                    reason=f"over graph budget ({path_cost[i]} needed, {max(0, remaining)} left)",
                ))
        chosen_idx.sort()  # keep the incoming order for readability
        chosen_paths = [path_list[i] for i in chosen_idx]

        numbers: dict[str, list[int]] = {}
        for src in sources:
            numbers.setdefault(src.node_id, []).append(src.index)
        snippets_text = "\n\n".join(self._snippet_block(f"[{s.index}]", c) for s, c in zip(sources, selected))
        if not snippets_text:
            snippets_text = _NO_SNIPPETS
            warnings.append("no snippets fit or none were retrieved")
        paths_text = "\n".join(render_path(p, numbers) for p in chosen_paths)

        result = ContextResult(
            route=Route.MICRO,
            system_prompt=SYSTEM_PROMPT,
            user_prompt=self._micro_prompt(snippets_text, paths_text, question),
            sources=sources,
            graph_paths=chosen_paths,
            dropped=dropped,
            warnings=warnings,
        )
        return self._finish(result)

    @staticmethod
    def _micro_prompt(snippets: str, paths: str, question: str) -> str:
        parts = ["Code snippets (cite by number):", snippets]
        if paths:
            parts += [
                "",
                "Call-graph paths (static analysis; edges marked \"possible ... unresolved\" are uncertain; "
                "[n] after a node refers to the snippet containing it):",
                paths,
            ]
        parts += ["", f"Question: {question}"]
        return "\n".join(parts)

    def _snippet_block(self, label: str, chunk: Chunk) -> str:
        fence = _fence(chunk.text)
        header = f"{label} {chunk.file_path}:{chunk.start_line}-{chunk.end_line} ({chunk.kind.value} {chunk.node_id})"
        return f"{header}\n{fence}{chunk.language}\n{chunk.text}\n{fence}"

    def _source_for(self, index: int, chunk: Chunk) -> SourceRef:
        limit = self._cfg.citation_snippet_max_chars
        preview = chunk.text if len(chunk.text) <= limit else chunk.text[: limit - 3] + "..."
        return SourceRef(
            index=index, file_path=chunk.file_path, start_line=chunk.start_line, end_line=chunk.end_line,
            node_id=chunk.node_id, kind=chunk.kind, chunk_id=chunk.chunk_id, snippet=preview,
        )

    # ---- macro route ------------------------------------------------------------------- #

    def build_macro(self, question: str, repo_map: RepoMap) -> ContextResult:
        """Prompt from repo-map sections (priority order), numbering each cited location."""
        cfg = self._cfg
        warnings: list[str] = []
        dropped: list[DroppedItem] = []
        question = self._fit_question(question, warnings)

        template_tokens = cfg.prompt_overhead_tokens + self._est(self._macro_prompt("", question))
        remaining = max(0, min(cfg.prompt_budget_tokens, cfg.macro_context_max_tokens) - template_tokens)
        numbering = _Numbering()
        rendered: list[str] = []

        for section in repo_map.sections(question, cfg):
            fitted = self._fit_section(section, numbering, remaining)
            if fitted is None:
                dropped.append(DroppedItem(
                    kind=ContextItemKind.REPO_MAP, identifier=section.name, est_tokens=section.est_tokens(cfg),
                    reason=f"over budget ({remaining} tokens left)",
                ))
                continue
            text, kept_lines, trial = fitted
            cost = self._est(text) + 1
            remaining -= cost
            numbering = trial
            rendered.append(text)
            if kept_lines < len(section.lines):
                omitted = MapSection(section.name, section.priority, section.title, section.lines[kept_lines:])
                dropped.append(DroppedItem(
                    kind=ContextItemKind.REPO_MAP, identifier=f"{section.name} (last {len(section.lines) - kept_lines} lines)",
                    est_tokens=omitted.est_tokens(cfg), reason=f"section truncated to {kept_lines}/{len(section.lines)} lines",
                ))

        sources = [self._source_for_ref(n, ref) for ref, n in sorted(numbering.by_ref.items(), key=lambda kv: kv[1])]
        if not rendered:
            warnings.append("no repo-map section fit the budget")
        result = ContextResult(
            route=Route.MACRO,
            system_prompt=SYSTEM_PROMPT + MACRO_SYSTEM_SUFFIX,
            user_prompt=self._macro_prompt("\n\n".join(rendered), question),
            sources=sources,
            dropped=dropped,
            warnings=warnings,
        )
        return self._finish(result)

    def _fit_section(self, section: MapSection, numbering: _Numbering, remaining: int) -> Optional[tuple[str, int, _Numbering]]:
        """Largest prefix of ``section`` (whole section preferred) that fits ``remaining`` tokens."""
        total = len(section.lines)

        def attempt(count: int) -> tuple[str, _Numbering]:
            trial = numbering.copy()
            text = section.render(trial, max_lines=count)
            if count < total:
                text += f"\n... ({total - count} more lines omitted)"
            return text, trial

        text, trial = attempt(total)
        if self._est(text) + 1 <= remaining:
            return text, total, trial
        low, high, best = 1, total - 1, None  # binary search: cost grows with the number of lines kept
        while low <= high:
            mid = (low + high) // 2
            text, trial = attempt(mid)
            if self._est(text) + 1 <= remaining:
                best = (text, mid, trial)
                low = mid + 1
            else:
                high = mid - 1
        return best

    @staticmethod
    def _macro_prompt(map_text: str, question: str) -> str:
        return (
            "Repository map (generated by static analysis; [n] marks a citable location):\n"
            f"{map_text}\n\nQuestion: {question}"
        )

    @staticmethod
    def _source_for_ref(index: int, ref: MapRef) -> SourceRef:
        return SourceRef(
            index=index, file_path=ref.file_path, start_line=ref.start_line, end_line=ref.end_line,
            node_id=ref.node_id or ref.file_path, kind=ref.kind, snippet=None,
        )


# Citation handling (deterministic; never trusts model-written paths or lines)

_MARKER_RE = re.compile(r"(?<![\w)])\[(\d+(?:\s*[,;-]\s*\d+)*)\]")
_CODE_SPAN_RE = re.compile(r"(```|~~~).*?(\1|\Z)|`[^`\n]*`", re.DOTALL)
_MAX_RANGE = 50  # ``[1-999]`` must not expand into a huge set


def _code_spans(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in _CODE_SPAN_RE.finditer(text)]


def _expand_marker(body: str) -> list[int]:
    """``"1, 3"`` -> ``[1, 3]``; ``"2-4"`` -> ``[2, 3, 4]`` (ranges larger than ``_MAX_RANGE`` give only their ends)."""
    numbers: list[int] = []
    for piece in re.split(r"\s*[,;]\s*", body):
        if "-" in piece:
            low_text, high_text = (x.strip() for x in piece.split("-", 1))
            low, high = int(low_text), int(high_text)
            if low <= high and high - low <= _MAX_RANGE:
                numbers.extend(range(low, high + 1))
            else:
                numbers.extend([low, high])
        else:
            numbers.append(int(piece))
    return numbers


def extract_citation_numbers(text: str) -> list[int]:
    """All citation numbers in ``text``, in order of appearance (duplicates kept).

    Recognises ``[2]``, ``[1, 3]``, ``[2-4]`` and ``[1][2]``. Markers inside
    fenced or inline code, and indexing such as ``arr[1]``, are ignored.
    """
    spans = _code_spans(text)
    found: list[int] = []
    for match in _MARKER_RE.finditer(text):
        if any(start <= match.start() < end for start, end in spans):
            continue
        found.extend(_expand_marker(match.group(1)))
    return found


def sanitize_answer(
    answer: str, source_count: int, mode: Literal["flag", "drop"] = "flag"
) -> tuple[str, list[int]]:
    """Check markers against ``1..source_count``.

    Returns ``(answer, invalid_numbers)``. Invalid numbers are returned sorted
    and unique. In ``"flag"`` mode a marker containing an invalid number gets a
    visible ``?`` (``[7]`` -> ``[7?]``; ``[1, 9]`` -> ``[1, 9?]``); in ``"drop"``
    mode the whole marker is removed. Valid markers and code are untouched.
    """
    spans = _code_spans(answer)
    invalid: set[int] = set()

    def replace(match: re.Match[str]) -> str:
        if any(start <= match.start() < end for start, end in spans):
            return match.group(0)
        numbers = _expand_marker(match.group(1))
        bad = [n for n in numbers if not 1 <= n <= source_count]
        if not bad:
            return match.group(0)
        invalid.update(bad)
        if mode == "drop":
            return ""
        flagged = re.sub(r"\d+", lambda m: m.group(0) + ("?" if not 1 <= int(m.group(0)) <= source_count else ""), match.group(1))
        return f"[{flagged}]"

    cleaned = _MARKER_RE.sub(replace, answer)
    return cleaned, sorted(invalid)


def cited_numbers(answer: str, source_count: int) -> set[int]:
    """Valid source numbers that the answer actually cites."""
    return {n for n in extract_citation_numbers(answer) if 1 <= n <= source_count}


def build_citations(sources: Sequence[SourceRef], cited: set[int]) -> list[Citation]:
    """Citation list from metadata only; ``cited`` marks sources the answer referenced."""
    return [
        Citation(
            index=s.index, file_path=s.file_path, start_line=max(1, s.start_line), end_line=max(1, s.end_line, s.start_line),
            node_id=s.node_id, kind=s.kind, cited=s.index in cited, snippet=s.snippet,
        )
        for s in sources
    ]


# CLI: prompt inspector (``python -m core.context "question" [--offline]``)


def _main() -> None:
    from core.indexer import HashingEmbedder, Indexer, OllamaEmbedder
    from core.repo_map import QueryRouter, known_symbols_from_graph

    parser = argparse.ArgumentParser(description="Show the exact prompt the engine would build from the current index.")
    parser.add_argument("question")
    parser.add_argument("--route", choices=["auto", "macro", "micro"], default="auto")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--hops", type=int, choices=[1, 2], default=None)
    parser.add_argument("--offline", action="store_true", help="Use the non-semantic HashingEmbedder (no Ollama)")
    args = parser.parse_args()

    cfg = get_settings()
    configure_logging(cfg)
    embedder: Any = HashingEmbedder(cfg.embed_dim) if args.offline else OllamaEmbedder(cfg)
    with Indexer(cfg, embedder) as indexer:
        graph, repo_map = indexer.load_graph(), indexer.load_repo_map()
        route = Route(args.route) if args.route != "auto" else QueryRouter(cfg).route(args.question, known_symbols_from_graph(graph)).route
        builder = ContextBuilder(cfg)
        if route is Route.MACRO:
            result = builder.build_macro(args.question, repo_map)
        else:
            hits = indexer.search_hybrid(args.question, args.top_k or cfg.top_k)
            seeds = [h.chunk.node_id for h in hits]
            hood = graph.neighborhood(seeds, hops=args.hops or cfg.default_hops, direction="both")
            result = builder.build_micro(args.question, hits, hood.paths)
    logger.info("Route: %s | sources: %d | paths: %d | dropped: %d | ~%d/%d tokens",
                result.route.value, len(result.sources), len(result.graph_paths), len(result.dropped),
                result.est_prompt_tokens, result.prompt_limit_tokens)
    logger.info("SYSTEM:\n%s\n\nUSER:\n%s", result.system_prompt, result.user_prompt)


if __name__ == "__main__":
    _main()