"""The query pipeline: route -> retrieve -> (rerank) -> graph -> prompt -> LLM -> validate.

Per question
------------
1. **Route** (``QueryRouter``): ``macro`` -> answer from the repo map;
   ``micro`` -> retrieval. The chosen route and the evidence are returned.
2. **Retrieve** (micro): hybrid search (dense + BM25 fused with RRF). With
   the reranker on, ``rerank_candidates`` (~20) fused candidates are re-scored
   by FlashRank and cut to ``top_k``; otherwise the top ``top_k`` fused
   candidates are used directly.
3. **Graph expansion** (micro): ``neighborhood`` of the *retrieved chunks'
   node ids* (1 or 2 hops), capped; unresolved edges stay labelled.
4. **Prompt** (``ContextBuilder``): token budgeting, numbered sources,
   dropped-context report.
5. **LLM** (Ollama, streamed).
6. **Validate**: ``[n]`` markers are checked against the numbered sources;
   citations are built from metadata only (never from model text).

Failure behaviour
-----------------
* No index / indexing in progress -> ``IndexNotReadyError`` / ``IndexBusyError``
  (from the indexer). Embedding or LLM backend down -> ``EmbeddingError`` /
  ``LLMError`` with an actionable message.
* A reranker that cannot load (no flashrank, bad model name, no network for
  the first download) is **not fatal**: the request continues with the fused
  order and the response carries a warning. The failure is remembered for the
  process lifetime; restart to retry.
* ``stream()`` converts errors into an ``error`` event (HTTP headers are
  already sent by then); ``answer()`` raises.

Token-estimate check
--------------------
Ollama reports ``prompt_eval_count``. If it exceeds our estimate, the
estimate under-counted (a warning is attached and the stats record it). If it
is close to ``num_ctx`` the prompt was probably truncated. Caveat: Ollama's
prompt cache can make the reported number *lower* than the true prompt size,
so a low number proves nothing; only "actual > estimate" is conclusive.

Honest limitations
------------------
* The reranker models were trained on natural-language passages, not code;
  whether they help is an empirical question (``eval/``), which is why it is a
  toggle.
* The LLM can ignore the prompt, cite a valid number for a wrong claim, or
  misread a path. Validation catches *invalid references*, not wrong reasoning.
* Everything runs on one machine: expect tens of seconds per answer on CPU.
"""

from __future__ import annotations

import argparse
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Iterator, Literal, Optional, Protocol, Sequence

from pydantic import BaseModel, Field

from config import Settings, configure_logging, get_settings
from core.context import (
    ContextBuilder,
    ContextResult,
    build_citations,
    cited_numbers,
    sanitize_answer,
)
from core.graph_builder import CodeGraph, Neighborhood
from core.indexer import (
    HashingEmbedder,
    Indexer,
    IndexerError,
    OllamaEmbedder,
    list_ollama_models,
    model_available,
)
from core.models import HealthResponse, QueryRequest, QueryResponse, Route, ScoredChunk
from core.repo_map import (
    QueryRouter,
    RouteDecision,
    build_router_prompt,
    known_symbols_from_graph,
    parse_router_answer,
)

logger = logging.getLogger(__name__)

RetrievalMode = Literal["dense", "bm25", "hybrid"]
#: Enough tokens for the one-word router answer ("macro"/"micro") plus slack.
_ROUTER_MAX_TOKENS = 4
#: Prompt-token reports this close to ``num_ctx`` suggest Ollama truncated the prompt.
_TRUNCATION_MARGIN = 8


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class EngineError(Exception):
    """Base class for engine failures."""


class LLMError(EngineError):
    """The language model backend failed (unreachable, model missing, request failed)."""


class RerankUnavailable(EngineError):
    """The reranker cannot be used (not installed, bad model name, model not loadable)."""


# --------------------------------------------------------------------------- #
# LLM backend
# --------------------------------------------------------------------------- #


@dataclass
class LLMDelta:
    """One streamed piece of a generation."""

    text: str = ""
    done: bool = False
    done_reason: Optional[str] = None
    prompt_eval_count: Optional[int] = None
    eval_count: Optional[int] = None


class LLM(Protocol):
    """Chat backend used by the engine."""

    model_name: str

    def stream_chat(self, messages: Sequence[dict[str, str]], *, max_tokens: int) -> Iterator[LLMDelta]:
        """Stream a completion."""

    def complete(self, messages: Sequence[dict[str, str]], *, max_tokens: int) -> str:
        """Non-streaming completion (used for the router fallback)."""


class OllamaLLM:
    """``qwen2.5-coder:7b`` (configurable) through the Ollama chat API with ``num_ctx`` set."""

    def __init__(self, settings: Optional[Settings] = None, client: Any = None) -> None:
        self._cfg = settings or get_settings()
        if client is None:
            import ollama

            client = ollama.Client(host=self._cfg.ollama_base_url, timeout=self._cfg.ollama_timeout_s)
        self._client = client
        self.model_name = self._cfg.llm_model

    @property
    def client(self) -> Any:
        """The underlying Ollama client."""
        return self._client

    @property
    def health_client(self) -> Any:
        """A client with a short timeout for ``/health`` (a hung Ollama must not hang the check)."""
        if getattr(self, "_health_client", None) is None:
            import ollama

            self._health_client = ollama.Client(host=self._cfg.ollama_base_url, timeout=self._cfg.health_timeout_s)
        return self._health_client

    def _options(self, max_tokens: int, temperature: Optional[float] = None) -> dict[str, Any]:
        return {
            "num_ctx": self._cfg.num_ctx,
            "num_predict": max_tokens,
            "temperature": self._cfg.temperature if temperature is None else temperature,
        }

    def stream_chat(self, messages: Sequence[dict[str, str]], *, max_tokens: int) -> Iterator[LLMDelta]:
        try:
            stream = self._client.chat(
                model=self.model_name, messages=list(messages), stream=True,
                options=self._options(max_tokens), keep_alive=self._cfg.ollama_keep_alive,
            )
            for part in stream:
                yield LLMDelta(
                    text=part.message.content or "",
                    done=bool(part.done),
                    done_reason=part.done_reason,
                    prompt_eval_count=part.prompt_eval_count,
                    eval_count=part.eval_count,
                )
        except Exception as exc:  # noqa: BLE001 - translated into one actionable type
            raise self._translate(exc) from exc

    def complete(self, messages: Sequence[dict[str, str]], *, max_tokens: int) -> str:
        try:
            response = self._client.chat(
                model=self.model_name, messages=list(messages), stream=False,
                options=self._options(max_tokens, temperature=0.0), keep_alive=self._cfg.ollama_keep_alive,
            )
            return response.message.content or ""
        except Exception as exc:  # noqa: BLE001
            raise self._translate(exc) from exc

    def _translate(self, exc: Exception) -> LLMError:
        if isinstance(exc, LLMError):
            return exc
        status = getattr(exc, "status_code", None)
        if status == 404:
            return LLMError(f"LLM {self.model_name!r} not found in Ollama. Run: ollama pull {self.model_name}")
        if isinstance(exc, (ConnectionError, OSError)):
            return LLMError(f"Cannot reach Ollama at {self._cfg.ollama_base_url}. Is `ollama serve` running?")
        try:
            import httpx

            if isinstance(exc, httpx.TimeoutException):
                return LLMError(f"Ollama did not answer within {self._cfg.ollama_timeout_s:.0f}s (CPU inference is slow; raise RAG_OLLAMA_TIMEOUT_S).")
            if isinstance(exc, httpx.HTTPError):
                return LLMError(f"Ollama request failed: {exc}")
        except ImportError:  # pragma: no cover
            pass
        return LLMError(f"LLM request failed ({exc.__class__.__name__}): {exc}")


class EchoLLM:
    """Stand-in for dry runs: no model call. Cites source [1] so the plumbing can be inspected."""

    model_name = "echo-dry-run"

    def stream_chat(self, messages: Sequence[dict[str, str]], *, max_tokens: int) -> Iterator[LLMDelta]:
        for word in "(dry run: no language model was called) See [1].".split(" "):
            yield LLMDelta(text=word + " ")
        yield LLMDelta(done=True, done_reason="stop")

    def complete(self, messages: Sequence[dict[str, str]], *, max_tokens: int) -> str:
        return "micro"


# --------------------------------------------------------------------------- #
# Reranker
# --------------------------------------------------------------------------- #


class Reranker(Protocol):
    """Re-scores fused candidates."""

    def rerank(self, query: str, candidates: Sequence[ScoredChunk], top_n: int) -> list[ScoredChunk]:
        """Return the best ``top_n`` candidates, best first, with ``rerank_score`` set."""

    def status(self) -> str:
        """``"untested"``, ``"ready"``, or ``"unavailable: <reason>"``."""


def supported_reranker_models() -> list[str]:
    """Model names FlashRank knows (its ``model_file_map``)."""
    try:
        from flashrank.Config import model_file_map
    except ImportError as exc:
        raise RerankUnavailable("flashrank is not installed (pip install flashrank)") from exc
    return sorted(model_file_map)


def validate_reranker_model(name: str) -> None:
    """Raise ``ValueError`` unless ``name`` is in FlashRank's supported list."""
    supported = supported_reranker_models()
    if name not in supported:
        raise ValueError(f"Unknown FlashRank model {name!r}. Supported: {', '.join(supported)}")


class FlashRankReranker:
    """Cross-encoder reranking via FlashRank (ONNX, CPU).

    The model is loaded lazily on first use (``scripts/setup_models.sh``
    pre-downloads it). A failed load is remembered; see the module docstring.
    """

    #: Passage characters per model token that are sent (the model truncates beyond ``max_length``).
    _CHARS_PER_TOKEN_SENT = 4

    def __init__(self, settings: Optional[Settings] = None, ranker_factory: Any = None) -> None:
        self._cfg = settings or get_settings()
        self._factory = ranker_factory
        self._ranker: Any = None
        self._failure: Optional[str] = None
        self._lock = threading.Lock()

    def status(self) -> str:
        if self._failure:
            return f"unavailable: {self._failure}"
        return "ready" if self._ranker is not None else "untested"

    def _load(self) -> Any:
        if self._ranker is not None:
            return self._ranker
        if self._failure:
            raise RerankUnavailable(self._failure)
        try:
            validate_reranker_model(self._cfg.reranker_model)
            factory = self._factory
            if factory is None:
                from flashrank import Ranker

                factory = Ranker
            self._cfg.models_cache_dir.mkdir(parents=True, exist_ok=True)
            self._ranker = factory(
                model_name=self._cfg.reranker_model,
                cache_dir=str(self._cfg.models_cache_dir),
                max_length=self._cfg.reranker_max_length,
            )
            logger.info("Reranker %s loaded", self._cfg.reranker_model)
            return self._ranker
        except RerankUnavailable as exc:
            self._failure = str(exc)
            raise
        except Exception as exc:  # noqa: BLE001 - offline first run, corrupt cache, bad name, ...
            self._failure = f"{exc.__class__.__name__}: {str(exc)[:200]}"
            logger.warning("Reranker unavailable (%s). Run scripts/setup_models.sh while online.", self._failure)
            raise RerankUnavailable(self._failure) from exc

    def rerank(self, query: str, candidates: Sequence[ScoredChunk], top_n: int) -> list[ScoredChunk]:
        if not candidates:
            return []
        with self._lock:
            ranker = self._load()
            from flashrank import RerankRequest

            limit = self._cfg.reranker_max_length * self._CHARS_PER_TOKEN_SENT
            passages = [
                {"id": index, "text": cand.chunk.embedding_text[:limit], "meta": {"chunk_id": cand.chunk.chunk_id}}
                for index, cand in enumerate(candidates)
            ]
            try:
                results = ranker.rerank(RerankRequest(query=query, passages=passages))
            except Exception as exc:  # noqa: BLE001
                raise RerankUnavailable(f"rerank call failed: {exc.__class__.__name__}: {exc}") from exc
        ordered = sorted(results, key=lambda r: -float(r["score"]))[:top_n]
        return [candidates[int(r["id"])].model_copy(update={"rerank_score": float(r["score"])}) for r in ordered]


# --------------------------------------------------------------------------- #
# Results and events
# --------------------------------------------------------------------------- #


@dataclass
class Retrieval:
    """Retrieval outcome (also used by the eval harness)."""

    #: Final chunks, best first (after optional rerank), at most ``top_k``.
    chunks: list[ScoredChunk] = field(default_factory=list)
    #: The candidate list before reranking (same as ``chunks`` when not reranked).
    candidates: list[ScoredChunk] = field(default_factory=list)
    neighborhood: Optional[Neighborhood] = None
    reranked: bool = False
    timings: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


class StreamEvent(BaseModel):
    """One server-sent event of ``stream()``."""

    event: Literal["route", "token", "final", "error"]
    data: dict[str, Any] = Field(default_factory=dict)


class EstimatorStats:
    """Running comparison of our prompt-token estimate with Ollama's report (lower-bound caveat applies)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.count = 0
        self.under_count = 0
        self.max_ratio = 0.0
        self._ratio_sum = 0.0

    def record(self, estimated: int, actual: int) -> None:
        if estimated <= 0 or actual <= 0:
            return
        ratio = actual / estimated
        with self._lock:
            self.count += 1
            self._ratio_sum += ratio
            self.max_ratio = max(self.max_ratio, ratio)
            if actual > estimated:
                self.under_count += 1

    def summary(self) -> dict[str, float]:
        """Counts and ratios (``actual / estimated``)."""
        with self._lock:
            mean = self._ratio_sum / self.count if self.count else 0.0
            return {"samples": self.count, "under_counted": self.under_count, "mean_ratio": round(mean, 3), "max_ratio": round(self.max_ratio, 3)}


@dataclass
class _Prepared:
    decision: RouteDecision
    context: ContextResult
    retrieval: Optional[Retrieval]
    timings: dict[str, float]
    started: float


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #


class RAGEngine:
    """Answers questions over the current index."""

    def __init__(
        self,
        indexer: Indexer,
        settings: Optional[Settings] = None,
        llm: Optional[LLM] = None,
        reranker: Optional[Reranker] = None,
    ) -> None:
        self._cfg = settings or indexer.settings
        self._indexer = indexer
        self._llm: LLM = llm or OllamaLLM(self._cfg)
        self._reranker: Reranker = reranker or FlashRankReranker(self._cfg)
        classifier = self._llm_route if self._cfg.use_llm_router_fallback else None
        self._router = QueryRouter(self._cfg, classifier)
        self._builder = ContextBuilder(self._cfg)
        self.estimator = EstimatorStats()
        self._known: tuple[Optional[CodeGraph], frozenset[str]] = (None, frozenset())

    # ---- helpers ------------------------------------------------------------ #

    def _llm_route(self, question: str) -> Optional[Route]:
        text = self._llm.complete([{"role": "user", "content": build_router_prompt(question)}], max_tokens=_ROUTER_MAX_TOKENS)
        return parse_router_answer(text)

    def _known_symbols(self, graph: CodeGraph) -> frozenset[str]:
        cached_graph, names = self._known
        if cached_graph is not graph:
            names = known_symbols_from_graph(graph)
            self._known = (graph, names)
        return names

    @staticmethod
    def _ms(start: float) -> float:
        return round((time.perf_counter() - start) * 1000.0, 1)

    # ---- retrieval ------------------------------------------------------------ #

    def retrieve(
        self,
        question: str,
        *,
        top_k: Optional[int] = None,
        mode: RetrievalMode = "hybrid",
        use_reranker: bool = False,
        hops: int = 1,
        use_graph: bool = True,
    ) -> Retrieval:
        """Ranked chunks (and optionally the graph neighbourhood) for ``question``.

        ``mode`` selects dense-only, BM25-only, or the RRF hybrid; the other
        switches reproduce the ablation configurations of the eval harness.
        """
        cfg = self._cfg
        k = top_k or cfg.top_k
        pool = max(cfg.rerank_candidates, k) if use_reranker else k
        result = Retrieval()

        start = time.perf_counter()
        if mode == "dense":
            candidates = self._indexer.search_dense(question, pool)
        elif mode == "bm25":
            candidates = self._indexer.search_bm25(question, pool)
        else:
            candidates = self._indexer.search_hybrid(question, top_n=pool)
        result.timings["retrieve_ms"] = self._ms(start)
        result.candidates = candidates
        result.chunks = candidates[:k]

        if use_reranker and candidates:
            start = time.perf_counter()
            try:
                result.chunks = self._reranker.rerank(question, candidates, k)
                result.reranked = True
            except RerankUnavailable as exc:
                result.warnings.append(f"reranker unavailable, used the fused order instead ({exc})")
            result.timings["rerank_ms"] = self._ms(start)

        if use_graph and result.chunks:
            start = time.perf_counter()
            graph = self._indexer.load_graph()
            result.neighborhood = graph.neighborhood(
                [c.chunk.node_id for c in result.chunks], hops=hops, direction="both", max_nodes=cfg.graph_max_nodes
            )
            result.timings["graph_ms"] = self._ms(start)
        return result

    # ---- pipeline ------------------------------------------------------------------ #

    def _prepare(self, request: QueryRequest) -> _Prepared:
        started = time.perf_counter()
        timings: dict[str, float] = {}
        graph = self._indexer.load_graph()  # raises IndexNotReadyError / IndexBusyError
        repo_map = self._indexer.load_repo_map()

        start = time.perf_counter()
        decision = self._router.route(request.question, self._known_symbols(graph))
        timings["route_ms"] = self._ms(start)

        retrieval: Optional[Retrieval] = None
        start = time.perf_counter()
        if decision.route is Route.MACRO:
            context = self._builder.build_macro(request.question, repo_map)
        else:
            retrieval = self.retrieve(
                request.question, top_k=request.top_k, mode="hybrid", use_reranker=request.use_reranker,
                hops=request.hops, use_graph=True,
            )
            timings.update(retrieval.timings)
            paths = retrieval.neighborhood.paths if retrieval.neighborhood else []
            build_start = time.perf_counter()
            context = self._builder.build_micro(request.question, retrieval.chunks, paths)
            timings["context_ms"] = self._ms(build_start)
        if decision.route is Route.MACRO:
            timings["context_ms"] = self._ms(start)
        return _Prepared(decision, context, retrieval, timings, started)

    def _finalize(self, prep: _Prepared, raw_answer: str, last: LLMDelta, first_token_ms: Optional[float], llm_ms: float) -> QueryResponse:
        cfg = self._cfg
        context = prep.context
        count = len(context.sources)
        answer, invalid = sanitize_answer(raw_answer, count, mode="flag")
        cited = cited_numbers(answer, count)
        citations = build_citations(context.sources, cited)

        warnings = list(context.warnings)
        if prep.retrieval:
            warnings.extend(prep.retrieval.warnings)
        if not raw_answer.strip():
            warnings.append("the model returned an empty answer")
        if invalid:
            warnings.append(f"the answer cited unknown source numbers {invalid}; they are marked with '?'")
        if count and not cited and raw_answer.strip():
            warnings.append("the answer cites none of the provided sources")
        if last.done_reason == "length":
            warnings.append(f"the answer was cut off at {cfg.generation_reserve_tokens} generated tokens")

        usage: dict[str, int] = {"est_prompt_tokens": context.est_prompt_tokens}
        if last.prompt_eval_count is not None:
            usage["prompt_tokens"] = last.prompt_eval_count
            self.estimator.record(context.est_prompt_tokens, last.prompt_eval_count)
            if last.prompt_eval_count > context.est_prompt_tokens:
                warnings.append(
                    f"token estimate under-counted: Ollama reports {last.prompt_eval_count} prompt tokens, we estimated "
                    f"{context.est_prompt_tokens}. Lower RAG_CHARS_PER_TOKEN (e.g. 2.8) to be safer."
                )
            if last.prompt_eval_count >= cfg.num_ctx - _TRUNCATION_MARGIN:
                warnings.append("the prompt filled the whole context window; Ollama probably truncated it")
        if last.eval_count is not None:
            usage["completion_tokens"] = last.eval_count

        timings = dict(prep.timings)
        if first_token_ms is not None:
            timings["llm_first_token_ms"] = first_token_ms
        timings["llm_ms"] = llm_ms
        timings["total_ms"] = self._ms(prep.started)
        return QueryResponse(
            answer=answer, route=context.route, citations=citations, invalid_citations=invalid,
            graph_paths=context.graph_paths, dropped_context=context.dropped, timings=timings,
            warnings=warnings, route_reason="; ".join(prep.decision.reasons[:4]) or prep.decision.method, usage=usage,
        )

    def _generate(self, request: QueryRequest) -> Iterator[tuple[str, Any]]:
        """Internal event stream: ``("route", decision)``, ``("token", str)``, ``("final", QueryResponse)``."""
        prep = self._prepare(request)
        yield "route", prep.decision
        pieces: list[str] = []
        last = LLMDelta()
        first_token_ms: Optional[float] = None
        start = time.perf_counter()
        for delta in self._llm.stream_chat(prep.context.messages(), max_tokens=self._cfg.generation_reserve_tokens):
            if delta.text:
                if first_token_ms is None:
                    first_token_ms = self._ms(start)
                pieces.append(delta.text)
                yield "token", delta.text
            if delta.done or delta.prompt_eval_count is not None or delta.eval_count is not None:
                last = delta
        yield "final", self._finalize(prep, "".join(pieces), last, first_token_ms, self._ms(start))

    def answer(self, request: QueryRequest) -> QueryResponse:
        """Run the whole pipeline and return the structured response. Raises on backend/index errors."""
        response: Optional[QueryResponse] = None
        for kind, payload in self._generate(request):
            if kind == "final":
                response = payload
        assert response is not None
        return response

    def stream(self, request: QueryRequest) -> Iterator[StreamEvent]:
        """Server-sent-event style stream: ``route``, many ``token``, then ``final`` (full response) or ``error``."""
        try:
            for kind, payload in self._generate(request):
                if kind == "route":
                    yield StreamEvent(event="route", data={"route": payload.route.value, "method": payload.method, "reasons": payload.reasons[:4]})
                elif kind == "token":
                    yield StreamEvent(event="token", data={"text": payload})
                else:
                    yield StreamEvent(event="final", data=payload.model_dump(mode="json"))
        except (IndexerError, EngineError) as exc:
            logger.warning("Query failed: %s", exc)
            yield StreamEvent(event="error", data={"kind": exc.__class__.__name__, "message": str(exc)})

    # ---- health / warmup ---------------------------------------------------------------- #

    def check_health(self) -> HealthResponse:
        """Ollama reachability, model availability, index status, reranker status (never raises)."""
        details: dict[str, str] = {}
        reachable = llm_ok = embed_ok = False
        client = getattr(self._llm, "health_client", None) or getattr(self._llm, "client", None)
        if client is not None:
            try:
                installed = list_ollama_models(client)
                reachable = True
                llm_ok = model_available(installed, self._cfg.llm_model)
                embed_ok = model_available(installed, self._cfg.embed_model)
                if not llm_ok:
                    details["llm"] = f"missing: ollama pull {self._cfg.llm_model}"
                if not embed_ok:
                    details["embeddings"] = f"missing: ollama pull {self._cfg.embed_model}"
            except Exception as exc:  # noqa: BLE001
                details["ollama"] = f"unreachable at {self._cfg.ollama_base_url} ({exc.__class__.__name__})"
        problems = self._indexer.check_consistency()
        if self._indexer.is_indexing:
            details["index"] = "indexing in progress"
        elif problems:
            details["index"] = "; ".join(problems)
        reranker_status = self._reranker.status()
        details["reranker"] = reranker_status
        details["token_estimate"] = str(self.estimator.summary())
        return HealthResponse(
            ollama_reachable=reachable, llm_model_available=llm_ok, embed_model_available=embed_ok,
            index_ready=self._indexer.is_ready(), reranker_available=not reranker_status.startswith("unavailable"),
            details=details,
        )

    def warmup(self) -> bool:
        """Load the LLM into memory with a one-token request. Returns success; never raises."""
        try:
            self._llm.complete([{"role": "user", "content": "ok"}], max_tokens=1)
            return True
        except EngineError as exc:
            logger.warning("LLM warm-up failed: %s", exc)
            return False


# --------------------------------------------------------------------------- #
# CLI: ``python -m core.rag_engine "question"``
# --------------------------------------------------------------------------- #


def _main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question about the indexed repository.")
    parser.add_argument("question")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--hops", type=int, choices=[1, 2], default=None)
    parser.add_argument("--rerank", dest="rerank", action="store_true", default=None)
    parser.add_argument("--no-rerank", dest="rerank", action="store_false")
    parser.add_argument("--stream", action="store_true", help="Print tokens as they arrive")
    parser.add_argument("--offline", action="store_true", help="Use the non-semantic HashingEmbedder for retrieval")
    parser.add_argument("--dry-run", action="store_true", help="Skip the LLM (EchoLLM) to inspect routing, retrieval and citations")
    args = parser.parse_args()

    cfg = get_settings()
    configure_logging(cfg)
    embedder: Any = HashingEmbedder(cfg.embed_dim) if args.offline else OllamaEmbedder(cfg)
    request = QueryRequest(
        question=args.question,
        **{k: v for k, v in {"top_k": args.top_k, "hops": args.hops, "use_reranker": args.rerank}.items() if v is not None},
    )
    try:
        with Indexer(cfg, embedder) as indexer:
            engine = RAGEngine(indexer, cfg, llm=EchoLLM() if args.dry_run else None)
            if args.stream:
                for event in engine.stream(request):
                    if event.event == "token":
                        print(event.data["text"], end="", flush=True)
                    elif event.event == "error":
                        raise SystemExit(f"\nERROR: {event.data['message']}")
                    elif event.event == "final":
                        print()
                        response = QueryResponse.model_validate(event.data)
            else:
                response = engine.answer(request)
    except (IndexerError, EngineError) as exc:
        raise SystemExit(f"ERROR: {exc}") from None
    if not args.stream:
        logger.info("ANSWER:\n%s", response.answer)
    logger.info("Route: %s (%s)", response.route.value, response.route_reason)
    for c in response.citations:
        logger.info("  [%d]%s %s:%d-%d %s %s", c.index, "*" if c.cited else " ", c.file_path, c.start_line, c.end_line, c.kind.value, c.node_id)
    for p in response.graph_paths[:8]:
        logger.info("  path: %s", p.describe())
    if response.dropped_context:
        logger.info("Dropped: %d items", len(response.dropped_context))
    logger.info("Timings (ms): %s | usage: %s", response.timings, response.usage)
    for w in response.warnings:
        logger.warning("WARNING: %s", w)


if __name__ == "__main__":
    _main()