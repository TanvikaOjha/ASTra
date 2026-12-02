from __future__ import annotations

import json
import logging
import queue
import threading
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Iterator, Optional

import os
import uvicorn
from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from config import Settings, configure_logging, get_settings
from core.indexer import (
    EmbeddingError,
    HashingEmbedder,
    IndexBusyError,
    Indexer,
    IndexerError,
    IndexNotReadyError,
    OllamaEmbedder,
)
from core.ingestor import IngestError, is_remote_source
from core.models import (
    HealthResponse,
    IndexCounts,
    IndexJobResponse,
    IndexRequest,
    IndexStatus,
    JobStatus,
    QueryRequest,
    QueryResponse,
)
from core.rag_engine import EchoLLM, EngineError, LLMError, RAGEngine, StreamEvent

logger = logging.getLogger(__name__)

API_VERSION = "1.0"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


# Error model



class ErrorDetail(BaseModel):
    """Machine-readable error with a human hint."""

    code: str
    message: str
    hint: Optional[str] = None


class ErrorResponse(BaseModel):
    """Body of every error response."""

    error: ErrorDetail


def describe_error(exc: BaseException) -> tuple[int, str, Optional[str]]:
    """Map an exception to ``(http_status, code, hint)``."""
    if isinstance(exc, IndexNotReadyError):
        return 409, "index_not_ready", "Index a repository first: POST /index with a local path or git URL."
    if isinstance(exc, IndexBusyError):
        return 503, "index_busy", "Indexing is in progress; retry when it finishes (see GET /index/{job_id})."
    if isinstance(exc, EmbeddingError):
        return 503, "embedding_unavailable", "Check that Ollama is running and the embedding model is pulled (scripts/setup_models.sh)."
    if isinstance(exc, LLMError):
        return 503, "llm_unavailable", "Check that Ollama is running and the language model is pulled (scripts/setup_models.sh)."
    if isinstance(exc, IngestError):
        return 400, "invalid_source", "Pass an existing local directory or a git URL (https, ssh, git, file)."
    if isinstance(exc, IndexerError):
        return 500, "index_error", "See the server log; re-indexing with force=true may help."
    if isinstance(exc, EngineError):
        return 500, "engine_error", "See the server log."
    return 500, "internal_error", "See the server log."


def _error_response(status: int, code: str, message: str, hint: Optional[str] = None, headers: Optional[dict[str, str]] = None) -> JSONResponse:
    body = ErrorResponse(error=ErrorDetail(code=code, message=message, hint=hint))
    return JSONResponse(status_code=status, content=body.model_dump(), headers=headers)



# Indexing jobs



class JobConflict(Exception):
    """Another indexing job is already running."""

    def __init__(self, active_job_id: str) -> None:
        super().__init__(f"Indexing job {active_job_id} is still running")
        self.active_job_id = active_job_id


@dataclass
class _Job:
    job_id: str
    source: str
    force: bool
    status: JobStatus = JobStatus.QUEUED
    stage: str = "queued"
    progress: float = 0.0
    counts: IndexCounts = field(default_factory=IndexCounts)
    error: Optional[str] = None
    warnings: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)


class JobManager:
    """Runs indexing jobs one at a time in a worker thread and tracks their state."""

    def __init__(self, indexer: Indexer, history_limit: int) -> None:
        self._indexer = indexer
        self._history_limit = history_limit
        self._lock = threading.Lock()
        self._jobs: "OrderedDict[str, _Job]" = OrderedDict()
        self._active: Optional[str] = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="indexing")

    def active_job_id(self) -> Optional[str]:
        """Id of the running or queued job, if any."""
        with self._lock:
            return self._active

    def submit(self, source: str, force: bool) -> str:
        """Queue a job and return its id; raises ``JobConflict`` if one is already active."""
        with self._lock:
            if self._active is not None:
                raise JobConflict(self._active)
            job = _Job(job_id=uuid.uuid4().hex[:12], source=source, force=force)
            self._jobs[job.job_id] = job
            self._active = job.job_id
            while len(self._jobs) > self._history_limit:
                oldest = next(iter(self._jobs))
                if oldest == self._active:
                    break
                del self._jobs[oldest]
        self._executor.submit(self._run, job)
        return job.job_id

    def get(self, job_id: str) -> Optional[IndexStatus]:
        """Snapshot of a job's state (``None`` if unknown or expired)."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return IndexStatus(
                status=job.status, stage=job.stage, progress=round(job.progress, 4), counts=job.counts.model_copy(),
                error=job.error, warnings=list(job.warnings), details=dict(job.details),
            )

    def shutdown(self) -> None:
        """Stop accepting work; a running job is not interrupted (see module docstring)."""
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _update(self, job: _Job, **changes: Any) -> None:
        with self._lock:
            for key, value in changes.items():
                setattr(job, key, value)

    def _run(self, job: _Job) -> None:
        self._update(job, status=JobStatus.RUNNING, stage="starting")
        try:
            report = self._indexer.index(
                job.source, job.force, progress=lambda stage, fraction: self._update(job, stage=stage, progress=fraction)
            )
            self._update(
                job, status=JobStatus.DONE, stage="done", progress=1.0, counts=report.counts, warnings=report.warnings,
                details={
                    "name": report.name, "commit": report.commit, "full_rebuild": report.full_rebuild,
                    "rebuild_reason": report.rebuild_reason, "up_to_date": report.up_to_date,
                    "chunks_embedded": report.chunks_embedded, "chunks_reused": report.chunks_reused,
                    "chunks_deleted": report.chunks_deleted, "timings_s": report.timings,
                },
            )
            logger.info("Job %s finished: %s", job.job_id, report.counts.model_dump())
        except Exception as exc:  # noqa: BLE001 - reported through the job, with traceback in the log
            logger.exception("Job %s failed", job.job_id)
            self._update(job, status=JobStatus.FAILED, error=f"{exc.__class__.__name__}: {exc}")
        finally:
            with self._lock:
                if self._active == job.job_id:
                    self._active = None



# App context and construction



@dataclass
class AppContext:
    """Process-wide singletons shared by the endpoints."""

    settings: Settings
    indexer: Indexer
    engine: RAGEngine
    jobs: JobManager


def _check_single_worker() -> None:
    concurrency = os.environ.get("WEB_CONCURRENCY", "1").strip() or "1"
    if concurrency != "1":
        raise RuntimeError(
            f"WEB_CONCURRENCY={concurrency}: this app must run with exactly one worker, because Qdrant local "
            "mode locks its storage folder. Unset WEB_CONCURRENCY or set it to 1."
        )


def _build_components(cfg: Settings) -> tuple[Indexer, RAGEngine]:
    if cfg.demo_mode:
        logger.warning("DEMO MODE: no Ollama. Embeddings are lexical hashes and answers are placeholders.")
        indexer = Indexer(cfg, HashingEmbedder(cfg.embed_dim))
        return indexer, RAGEngine(indexer, cfg, llm=EchoLLM())
    indexer = Indexer(cfg, OllamaEmbedder(cfg))
    return indexer, RAGEngine(indexer, cfg)


def get_ctx(request: Request) -> AppContext:
    """FastAPI dependency returning the application context."""
    return request.app.state.ctx  # type: ignore[no-any-return]


def create_app(settings: Optional[Settings] = None, *, indexer: Optional[Indexer] = None, engine: Optional[RAGEngine] = None) -> FastAPI:
    """Build the FastAPI app. Nothing heavy happens until start-up (so importing ``main`` is cheap).

    ``indexer``/``engine`` can be injected (tests); otherwise they are created
    from ``settings`` at start-up and the indexer is closed at shutdown.
    """
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(cfg)
        _check_single_worker()
        if cfg.api_host not in _LOOPBACK_HOSTS:
            logger.warning("API bound to %s without authentication: anyone who can reach it can index local paths. "
                           "Use 127.0.0.1 unless you know what you are doing.", cfg.api_host)
        owns_indexer = indexer is None
        if indexer is not None:
            ix, eng = indexer, engine or RAGEngine(indexer, cfg)
        else:
            ix, eng = _build_components(cfg)
        app.state.ctx = AppContext(cfg, ix, eng, JobManager(ix, cfg.job_history_limit))
        if cfg.warmup_on_start and not cfg.demo_mode:
            threading.Thread(target=eng.warmup, name="llm-warmup", daemon=True).start()
        logger.info("API ready (single worker, index %s)", "present" if ix.manifest else "empty")
        try:
            yield
        finally:
            app.state.ctx.jobs.shutdown()
            if owns_indexer:
                ix.close()

    app = FastAPI(
        title="GitHub Repository Analyzer (Code Graph-RAG)",
        version=API_VERSION,
        description="Local-first code Q&A: AST chunking, call/import graph, hybrid retrieval, local LLM. Single worker, no auth.",
        lifespan=lifespan,
    )

    # ---- error handlers --------------------------------------------------------- #

    @app.exception_handler(IndexerError)
    @app.exception_handler(EngineError)
    @app.exception_handler(IngestError)
    async def known_errors(_: Request, exc: Exception) -> JSONResponse:
        status, code, hint = describe_error(exc)
        headers = {"Retry-After": "5"} if code == "index_busy" else None
        if status >= 500:
            logger.error("%s: %s", code, exc)
        return _error_response(status, code, str(exc), hint, headers)

    @app.exception_handler(Exception)
    async def unexpected(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error", exc_info=exc)
        return _error_response(500, "internal_error", "Unexpected server error.", "See the server log.")

    error_docs: dict[int | str, dict[str, Any]] = {
        409: {"model": ErrorResponse, "description": "No index yet / an indexing job is already running"},
        503: {"model": ErrorResponse, "description": "Indexing in progress, or Ollama / a model is unavailable"},
    }

    # ---- endpoints ------------------------------------------------------------------ #

    @app.get("/", include_in_schema=False)
    def root() -> dict[str, Any]:
        return {"name": app.title, "version": API_VERSION, "docs": "/docs", "health": "/health"}

    @app.post("/index", status_code=202, response_model=IndexJobResponse, responses={**error_docs, 400: {"model": ErrorResponse}})
    def start_index(body: IndexRequest, ctx: AppContext = Depends(get_ctx)) -> Any:
        """Start indexing a git URL or local directory; returns a job id immediately."""
        source = body.source.strip()
        if not is_remote_source(source) and not Path(source).expanduser().is_dir():
            return _error_response(400, "invalid_source", f"Not a directory and not a git URL: {source!r}",
                                   "Pass an existing local directory or a git URL (https, ssh, git, file).")
        try:
            return IndexJobResponse(job_id=ctx.jobs.submit(source, body.force))
        except JobConflict as conflict:
            response = _error_response(409, "index_running", str(conflict), "Poll GET /index/{job_id} until it finishes.")
            response.headers["X-Active-Job-Id"] = conflict.active_job_id
            return response

    @app.get("/index", summary="Current index summary")
    def current_index(ctx: AppContext = Depends(get_ctx)) -> dict[str, Any]:
        """Files/chunks/nodes/edges of the stored index and the active job id (if any)."""
        return {**ctx.indexer.stats(), "active_job_id": ctx.jobs.active_job_id()}

    @app.get("/index/{job_id}", response_model=IndexStatus, responses={404: {"model": ErrorResponse}})
    def index_status(job_id: str, ctx: AppContext = Depends(get_ctx)) -> Any:
        """Progress of an indexing job."""
        status = ctx.jobs.get(job_id)
        if status is None:
            return _error_response(404, "job_not_found", f"No job {job_id!r} (jobs are kept in memory and expire).")
        return status

    @app.post("/query", response_model=QueryResponse, responses=error_docs)
    def query(body: QueryRequest, ctx: AppContext = Depends(get_ctx)) -> QueryResponse:
        """Answer a question about the indexed repository."""
        return ctx.engine.answer(body)

    @app.post("/query/stream", responses={**error_docs, 200: {"content": {"text/event-stream": {}}, "description": "SSE stream"}})
    def query_stream(body: QueryRequest, ctx: AppContext = Depends(get_ctx)) -> StreamingResponse:
        """Stream the answer as Server-Sent Events (``route``, ``token``..., ``final`` | ``error``)."""
        ctx.indexer.require_ready()  # fail with a proper HTTP status before the stream starts
        return StreamingResponse(
            sse_events(ctx.engine, body, ctx.settings.sse_keepalive_s),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
        )

    @app.get("/health", response_model=HealthResponse)
    def health(ctx: AppContext = Depends(get_ctx)) -> HealthResponse:
        """Never raises: reports Ollama reachability, model availability, index and reranker status."""
        report = ctx.engine.check_health()
        report.index_stats = ctx.indexer.stats()
        if ctx.settings.demo_mode:
            report.details["mode"] = "demo (no Ollama; placeholder answers)"
        return report

    return app



# Server-Sent Events



def format_sse(event: str, data: dict[str, Any]) -> str:
    """One SSE frame. JSON on a single ``data:`` line, so newlines in tokens are escaped."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def sse_events(engine: RAGEngine, request: QueryRequest, keepalive_s: float) -> Iterator[str]:
    """SSE frames for one query.

    A producer thread runs the engine and feeds a queue, so this generator can
    emit ``: keepalive`` comments while Ollama is still processing the prompt.
    If the client goes away, ``cancel`` is set and the producer stops (closing
    the engine's generator, which closes the Ollama stream) at the next token.
    """
    events: "queue.Queue[Optional[StreamEvent]]" = queue.Queue()
    cancel = threading.Event()

    def produce() -> None:
        stream = engine.stream(request)
        try:
            for event in stream:
                if cancel.is_set():
                    break
                events.put(event)
        except Exception as exc:  # noqa: BLE001 - engine.stream converts expected errors; this is the safety net
            logger.exception("Streaming failed")
            events.put(StreamEvent(event="error", data={"kind": exc.__class__.__name__, "message": str(exc)}))
        finally:
            stream.close()
            events.put(None)

    threading.Thread(target=produce, name="sse-producer", daemon=True).start()
    try:
        while True:
            try:
                item = events.get(timeout=keepalive_s)
            except queue.Empty:
                yield ": keepalive\n\n"
                continue
            if item is None:
                return
            yield format_sse(item.event, item.data)
    finally:
        cancel.set()


app = create_app()


def main() -> None:
    """Run the API with one worker (see module docstring for why)."""
    cfg = get_settings()
    uvicorn.run("main:app", host=cfg.api_host, port=cfg.api_port, workers=cfg.api_workers, log_level=cfg.log_level.lower())


if __name__ == "__main__":
    main()