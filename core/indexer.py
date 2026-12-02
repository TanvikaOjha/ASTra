"""Indexing and hybrid search: Qdrant (dense) + persisted BM25 (sparse) + RRF.

What lives where
----------------
* **Qdrant local mode** (``qdrant_path``): one point per chunk; the vector is
  the ``nomic-embed-text`` embedding of ``search_document: `` + header + text;
  the payload is the full ``Chunk`` (text included), so hits can be shown
  without any other store.
* **BM25** (``index_store/bm25.pkl``): tokenised corpus + chunk ids, rebuilt
  into a ``BM25Okapi`` on load. The pickle only ever contains lists of
  strings; it is treated as trusted local state and is checked against the
  sha256 recorded in the manifest before it is loaded.
* **Manifest** (``index_store/manifest.json``): per-file sha256 and, per
  file, ``{chunk_id: sha256(embedding_text)}``; embedding model/dimension/
  prefix and a chunker fingerprint; chunk counts; and a ``state`` flag
  (``building`` while the stores are being modified, ``complete`` after). It
  is what keeps Qdrant and BM25 in sync (``check_consistency``).
* **Graph and repo map** (``graph.json``, ``repo_map.json``) are rebuilt from
  scratch on every run that changes anything (cheap compared to embedding).

Incremental indexing
--------------------
Files are compared by sha256. Only added/changed files are re-chunked.
Within a changed file, a chunk whose id **and** embedding-text hash are
unchanged keeps its existing vector (only its payload is refreshed, because
line numbers may have moved); only genuinely new or modified chunks are
embedded. Chunks of removed/changed files that no longer exist are deleted by
id. A run reports ``added/updated/removed/unchanged`` file counts.

A full rebuild (collection wiped) happens when: ``force`` is set; there is no
usable manifest; the previous run did not finish (``state != complete``); the
embedding model, dimension, document prefix, chunker settings/version or the
repository root changed.

Honest limitations
------------------
* **One repository at a time.** Indexing another repository replaces the
  index.
* **Indexing blocks queries.** While a run is in progress, searches raise
  ``IndexBusyError`` instead of serving a half-updated index.
* **A crash mid-run** leaves ``state == "building"``; the next run then does a
  full rebuild (no resume).
* **Qdrant local mode** holds vectors in memory and does exact (brute-force)
  search; fine for the ~2k-file target, not for very large corpora. The
  storage folder is locked, so only one process may open it.
* **BM25Okapi quirk:** terms present in more than half of the documents get
  zero/negative IDF in this variant, so on tiny corpora (a handful of
  chunks) BM25 scores can be 0 for common words.
* **Ollama is only exercised through its documented client API here;** the
  unit tests use a stub client and ``HashingEmbedder``. ``HashingEmbedder``
  is a lexical hashing trick for offline tests/smoke runs, **not** a semantic
  embedding.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import pickle
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Optional, Protocol, Sequence

import numpy as np
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient, models as qmodels
from rank_bm25 import BM25Okapi

from config import Settings, configure_logging, get_settings
from core.graph_builder import CodeGraph, GraphBuilder
from core.ingestor import CHUNKER_VERSION, CodeChunker, SourceFile, discover_files, hash_file, resolve_source
from core.models import Chunk, IndexCounts, ScoredChunk, hash_text, point_id_for_chunk_id
from core.repo_map import RepoMap, build_repo_map

logger = logging.getLogger(__name__)

MANIFEST_VERSION = 1
_BM25_FORMAT_VERSION = 1
ProgressCallback = Callable[[str, float], None]


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class IndexerError(Exception):
    """Base class for indexer failures."""


class IndexBusyError(IndexerError):
    """An indexing run is in progress (searches and other runs must wait)."""


class IndexNotReadyError(IndexerError):
    """There is no complete, consistent index to search."""


class EmbeddingError(IndexerError):
    """The embedding backend failed (unreachable, model missing, wrong dimension)."""


# --------------------------------------------------------------------------- #
# Code-aware tokenizer (BM25)
# --------------------------------------------------------------------------- #

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+")
_PART_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")
_QUERY_STOPWORDS = frozenset(
    "the a an and or of to in on at for from with by is are was were be been it its this that these those "
    "how what where when why which who whom does do did can could should would will about into over under "
    "me my we our you your i please explain show tell give".split()
)


def tokenize_code(text: str) -> list[str]:
    """Split text into lowercase tokens, code-aware.

    Every identifier yields its lowercased original (``getuserid``,
    ``__init__``) **and**, when it has several parts, the parts of its
    ``snake_case`` / ``camelCase`` / ``PascalCase`` / ``HTTPServer2`` split
    (``get``, ``user``, ``id``). Single-character tokens are dropped.
    """
    tokens: list[str] = []
    for ident in _IDENT_RE.findall(text):
        lowered = ident.lower()
        parts = [p.lower() for p in _PART_RE.findall(ident)]
        if not parts:
            continue
        if len(lowered) > 1:
            tokens.append(lowered)
        if len(parts) > 1 or parts[0] != lowered:
            tokens.extend(p for p in parts if len(p) > 1 and p != lowered)
    return [sys.intern(t) for t in tokens]


def tokenize_query(text: str) -> list[str]:
    """``tokenize_code`` minus common English question words."""
    return [t for t in tokenize_code(text) if t not in _QUERY_STOPWORDS]


# --------------------------------------------------------------------------- #
# Reciprocal Rank Fusion
# --------------------------------------------------------------------------- #


def rrf_fuse(ranked_lists: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: ``score(d) = sum_i 1 / (k + rank_i(d))``.

    Ranks are 1-based and the sum runs only over the lists that contain
    ``d`` (absent documents contribute nothing). Duplicates inside one list
    count once, at their first position. Ties are broken by the best rank
    across lists, then by id, so the output is deterministic.
    """
    scores: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    for ranking in ranked_lists:
        for rank, doc in enumerate(dict.fromkeys(ranking), start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
            best_rank[doc] = min(best_rank.get(doc, rank), rank)
    return sorted(scores.items(), key=lambda item: (-item[1], best_rank[item[0]], item[0]))


# --------------------------------------------------------------------------- #
# Embedders
# --------------------------------------------------------------------------- #


class Embedder(Protocol):
    """Embedding backend. Implementations apply the task prefixes themselves."""

    model_name: str

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed chunk texts (document side)."""

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query (query side)."""


class OllamaEmbedder:
    """``nomic-embed-text`` via the Ollama client, with ``search_document:``/``search_query:`` prefixes.

    Requests use ``truncate=False`` so an over-long input is an error instead
    of a silent truncation; on such an error the batch is retried one text at
    a time and a still-too-long text is shortened step by step (and logged).
    """

    _SHRINK_FACTOR = 0.75
    _MAX_SHRINKS = 6

    def __init__(self, settings: Optional[Settings] = None, client: Any = None) -> None:
        self._cfg = settings or get_settings()
        if client is None:
            import ollama

            client = ollama.Client(host=self._cfg.ollama_base_url, timeout=self._cfg.ollama_timeout_s)
        self._client = client
        self.model_name = self._cfg.embed_model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        size = self._cfg.embed_batch_size
        for start in range(0, len(texts), size):
            batch = [self._cfg.doc_prefix + t for t in texts[start : start + size]]
            vectors.extend(self._embed_batch(batch))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch([self._cfg.query_prefix + text])[0]

    def _embed_batch(self, inputs: list[str]) -> list[list[float]]:
        try:
            return self._call(inputs)
        except _InputTooLong:
            return [self._embed_one(text) for text in inputs]

    def _embed_one(self, text: str) -> list[float]:
        current = text
        for attempt in range(self._MAX_SHRINKS + 1):
            try:
                return self._call([current])[0]
            except _InputTooLong:
                if attempt == self._MAX_SHRINKS:
                    break
                current = current[: int(len(current) * self._SHRINK_FACTOR)]
                logger.warning("Text exceeded the embedding context; shortened to %d chars (retry %d)", len(current), attempt + 1)
        raise EmbeddingError("A chunk is too long for the embedding model even after shortening it.")

    def _call(self, inputs: list[str]) -> list[list[float]]:
        import ollama

        try:
            response = self._client.embed(model=self.model_name, input=inputs, truncate=False)
        except ollama.ResponseError as exc:
            if exc.status_code == 404:
                raise EmbeddingError(f"Embedding model {self.model_name!r} not found in Ollama. Run: ollama pull {self.model_name}") from exc
            if exc.status_code == 400:
                raise _InputTooLong(str(exc)) from exc
            raise EmbeddingError(f"Ollama embedding request failed ({exc.status_code}): {exc}") from exc
        except (ConnectionError, OSError) as exc:
            raise EmbeddingError(f"Cannot reach Ollama at {self._cfg.ollama_base_url}. Is `ollama serve` running?") from exc
        embeddings = response["embeddings"]
        if len(embeddings) != len(inputs):
            raise EmbeddingError(f"Ollama returned {len(embeddings)} embeddings for {len(inputs)} inputs")
        return [[float(x) for x in vector] for vector in embeddings]


class _InputTooLong(Exception):
    """Internal: Ollama rejected an input as longer than the model context."""


class HashingEmbedder:
    """Deterministic *lexical* embedding (signed feature hashing) for offline tests.

    Uses the code-aware tokenizer, sub-linear term frequency and L2
    normalisation, so texts sharing identifiers are close. It has **no
    semantic understanding** and must not be mixed with real embeddings; the
    manifest records ``model_name`` and forces a rebuild if it changes.
    """

    model_name = "hashing-offline"

    def __init__(self, dim: int) -> None:
        self._dim = dim

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    def _vector(self, text: str) -> list[float]:
        counts: dict[str, int] = {}
        for token in tokenize_code(text):
            counts[token] = counts.get(token, 0) + 1
        vector = np.zeros(self._dim, dtype=np.float64)
        for token, count in counts.items():
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "big")
            vector[value % self._dim] += (1.0 if (value >> 40) & 1 else -1.0) * (1.0 + math.log(count))
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            vector[0] = 1.0
            norm = 1.0
        return (vector / norm).tolist()


def list_ollama_models(client: Any) -> set[str]:
    """Names of models installed in Ollama (``client.list()``)."""
    listing = client.list()
    return {m.model for m in listing.models if getattr(m, "model", None)}


def model_available(installed: Iterable[str], wanted: str) -> bool:
    """True if ``wanted`` is installed (``name`` matches ``name:latest``)."""
    names = set(installed)
    return wanted in names or (":" not in wanted and f"{wanted}:latest" in names)


# --------------------------------------------------------------------------- #
# Manifest
# --------------------------------------------------------------------------- #


class FileEntry(BaseModel):
    """What the index knows about one file."""

    sha256: str
    language: str
    #: ``{chunk_id: sha256(embedding_text)}`` in chunk order.
    chunks: dict[str, str] = Field(default_factory=dict)


class Manifest(BaseModel):
    """Index manifest (see module docstring)."""

    version: int = MANIFEST_VERSION
    state: Literal["building", "complete"] = "building"
    source: str = ""
    root: str = ""
    name: str = ""
    commit: Optional[str] = None
    embed_model: str = ""
    embed_dim: int = 0
    doc_prefix: str = ""
    chunker_fingerprint: str = ""
    files: dict[str, FileEntry] = Field(default_factory=dict)
    chunk_count: int = 0
    bm25_sha256: Optional[str] = None
    bm25_chunk_count: int = 0
    graph_nodes: int = 0
    graph_edges: int = 0
    skipped_files: int = 0
    updated_at: str = ""


def chunker_fingerprint(cfg: Settings) -> str:
    """Hash of everything that changes chunk boundaries/text (stored vectors depend on it)."""
    payload = {
        "chunker_version": CHUNKER_VERSION,
        "max_chunk_tokens": cfg.max_chunk_tokens,
        "chunk_overlap_tokens": cfg.chunk_overlap_tokens,
        "chars_per_token": cfg.chars_per_token,
        "header_signature_max_chars": cfg.header_signature_max_chars,
        "min_chunk_chars": cfg.min_chunk_chars,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    return hash_file(path)


# --------------------------------------------------------------------------- #
# BM25 index (persisted corpus)
# --------------------------------------------------------------------------- #


class BM25Index:
    """Tokenised corpus + ``BM25Okapi`` built on it. Immutable after construction."""

    def __init__(self, chunk_ids: list[str], tokens: list[list[str]]) -> None:
        if len(chunk_ids) != len(tokens):
            raise ValueError("chunk_ids and tokens must have the same length")
        self.chunk_ids = chunk_ids
        self.tokens = tokens
        self._bm25: Optional[BM25Okapi] = BM25Okapi(tokens) if tokens else None  # rank_bm25 divides by zero on []

    def __len__(self) -> int:
        return len(self.chunk_ids)

    def token_map(self) -> dict[str, list[str]]:
        """``{chunk_id: tokens}`` for reuse by the next incremental build."""
        return dict(zip(self.chunk_ids, self.tokens))

    def search(self, query_tokens: Sequence[str], top_n: int) -> list[tuple[str, float]]:
        """Top ``top_n`` ``(chunk_id, score)`` with score > 0, best first (ties keep corpus order)."""
        if self._bm25 is None or not query_tokens or top_n <= 0:
            return []
        scores = np.asarray(self._bm25.get_scores(list(query_tokens)))
        order = np.argsort(-scores, kind="stable")[:top_n]
        return [(self.chunk_ids[i], float(scores[i])) for i in order if scores[i] > 0.0]

    def save(self, path: Path) -> str:
        """Write atomically; returns the file's sha256."""
        payload = {"format": _BM25_FORMAT_VERSION, "chunk_ids": self.chunk_ids, "tokens": self.tokens}
        _atomic_write(path, pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
        return _sha256_file(path)

    @classmethod
    def load(cls, path: Path, expected_sha256: Optional[str]) -> "BM25Index":
        """Load after verifying the sha256 against the manifest. Raises ``IndexerError`` on any problem."""
        if not path.is_file():
            raise IndexerError(f"BM25 index file missing: {path}")
        if expected_sha256 is not None and _sha256_file(path) != expected_sha256:
            raise IndexerError("BM25 index file does not match the manifest (changed or corrupt)")
        try:
            payload = pickle.loads(path.read_bytes())  # noqa: S301 - trusted local file, sha256-verified above
            if payload.get("format") != _BM25_FORMAT_VERSION:
                raise IndexerError(f"Unsupported BM25 format {payload.get('format')!r}")
            return cls(list(payload["chunk_ids"]), [list(t) for t in payload["tokens"]])
        except IndexerError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise IndexerError(f"BM25 index file unreadable: {exc}") from exc


# --------------------------------------------------------------------------- #
# Progress
# --------------------------------------------------------------------------- #

_STAGES: dict[str, tuple[float, float]] = {
    "resolving": (0.00, 0.03),
    "discovering": (0.03, 0.06),
    "hashing": (0.06, 0.10),
    "chunking": (0.10, 0.25),
    "embedding": (0.25, 0.80),
    "storing": (0.80, 0.85),
    "bm25": (0.85, 0.88),
    "graph": (0.88, 0.96),
    "repo_map": (0.96, 0.99),
    "done": (1.0, 1.0),
}


class _Progress:
    """Maps stage-local fractions onto one overall 0..1 progress value."""

    def __init__(self, callback: Optional[ProgressCallback]) -> None:
        self._callback = callback

    def update(self, stage: str, fraction: float = 0.0) -> None:
        if self._callback is None:
            return
        low, high = _STAGES[stage]
        try:
            self._callback(stage, low + (high - low) * max(0.0, min(1.0, fraction)))
        except Exception:  # noqa: BLE001 - a broken observer must not abort indexing
            logger.exception("Progress callback failed")


@dataclass
class IndexReport:
    """Outcome of an indexing run."""

    counts: IndexCounts
    name: str
    root: str
    commit: Optional[str]
    full_rebuild: bool = False
    rebuild_reason: Optional[str] = None
    up_to_date: bool = False
    chunks_embedded: int = 0
    chunks_reused: int = 0
    chunks_deleted: int = 0
    timings: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Indexer
# --------------------------------------------------------------------------- #


class Indexer:
    """Owns the Qdrant client, BM25 index, manifest, and the index/search operations.

    Create **one** instance per process (Qdrant local mode locks its folder).
    """

    def __init__(self, settings: Optional[Settings] = None, embedder: Optional[Embedder] = None, client: Optional[QdrantClient] = None) -> None:
        self._cfg = settings or get_settings()
        self._cfg.ensure_dirs()
        self._embedder: Embedder = embedder or OllamaEmbedder(self._cfg)
        try:
            self._client = client or QdrantClient(path=str(self._cfg.qdrant_path))
        except RuntimeError as exc:
            raise IndexerError(
                f"Qdrant storage {self._cfg.qdrant_path} is locked by another process or client. "
                "Run exactly one API worker and one Indexer per process."
            ) from exc
        self._qlock = threading.RLock()
        self._index_lock = threading.Lock()
        self._indexing = threading.Event()
        self._bm25: Optional[BM25Index] = None
        self._graph: Optional[CodeGraph] = None
        self._repo_map: Optional[RepoMap] = None
        self._sha_cache: dict[Path, tuple[int, int, str]] = {}
        self._manifest: Optional[Manifest] = self._read_manifest()

    # ---- lifecycle ------------------------------------------------------ #

    def close(self) -> None:
        """Release the Qdrant storage lock."""
        with self._qlock:
            self._client.close()

    def __enter__(self) -> "Indexer":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @property
    def settings(self) -> Settings:
        """The settings this indexer was created with."""
        return self._cfg

    @property
    def embedder(self) -> Embedder:
        """The embedding backend (the engine embeds queries through the indexer)."""
        return self._embedder

    @property
    def manifest(self) -> Optional[Manifest]:
        """Current manifest, if any."""
        return self._manifest

    @property
    def is_indexing(self) -> bool:
        """True while ``index`` is running."""
        return self._indexing.is_set()

    def _read_manifest(self) -> Optional[Manifest]:
        path = self._cfg.manifest_path
        if not path.is_file():
            return None
        try:
            return Manifest.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Manifest unreadable (%s); the next run will rebuild the index", exc)
            return None

    def _write_manifest(self, manifest: Manifest) -> None:
        manifest.updated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        _atomic_write(self._cfg.manifest_path, manifest.model_dump_json().encode("utf-8"))
        self._manifest = manifest

    # ---- status / consistency ----------------------------------------------- #

    def _cached_sha256(self, path: Path) -> str:
        """sha256 of ``path``, recomputed only when its size or mtime changed."""
        stat = path.stat()
        cached = self._sha_cache.get(path)
        if cached and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
            return cached[2]
        digest = _sha256_file(path)
        self._sha_cache[path] = (stat.st_mtime_ns, stat.st_size, digest)
        return digest

    def check_consistency(self) -> list[str]:
        """Return a list of problems (empty = Qdrant, BM25, manifest, graph and map agree)."""
        manifest = self._manifest
        if manifest is None:
            return ["no manifest: nothing has been indexed"]
        problems: list[str] = []
        if manifest.state != "complete":
            problems.append("the last indexing run did not finish")
        with self._qlock:
            if not self._client.collection_exists(self._cfg.qdrant_collection):
                problems.append("Qdrant collection is missing")
            else:
                count = self._client.count(self._cfg.qdrant_collection, exact=True).count
                if count != manifest.chunk_count:
                    problems.append(f"Qdrant holds {count} points but the manifest lists {manifest.chunk_count} chunks")
        if manifest.bm25_chunk_count != manifest.chunk_count:
            problems.append("BM25 chunk count differs from the manifest chunk count")
        bm25_path = self._cfg.bm25_path
        if not bm25_path.is_file():
            problems.append("BM25 file is missing")
        elif manifest.bm25_sha256 and self._cached_sha256(bm25_path) != manifest.bm25_sha256:
            problems.append("BM25 file does not match the manifest")
        for label, path in (("graph", self._cfg.graph_path), ("repo map", self._cfg.repo_map_path)):
            if not path.is_file():
                problems.append(f"{label} file is missing")
        return problems

    def is_ready(self) -> bool:
        """True if an index exists, is consistent, and no indexing run is active."""
        return not self.is_indexing and not self.check_consistency()

    def stats(self) -> dict[str, Any]:
        """Summary for ``/health`` and the UI."""
        manifest = self._manifest
        if manifest is None:
            return {"indexed": False}
        return {
            "indexed": manifest.state == "complete",
            "state": manifest.state,
            "name": manifest.name,
            "root": manifest.root,
            "commit": manifest.commit,
            "files": len(manifest.files),
            "chunks": manifest.chunk_count,
            "nodes": manifest.graph_nodes,
            "edges": manifest.graph_edges,
            "embed_model": manifest.embed_model,
            "updated_at": manifest.updated_at,
            "indexing": self.is_indexing,
        }

    def require_ready(self) -> None:
        """Raise ``IndexBusyError`` / ``IndexNotReadyError`` unless searching is possible right now."""
        self._require_ready()

    def _require_ready(self) -> Manifest:
        if self.is_indexing:
            raise IndexBusyError("An indexing run is in progress; try again when it finishes.")
        manifest = self._manifest
        if manifest is None or manifest.state != "complete":
            raise IndexNotReadyError("No complete index yet. Index a repository first.")
        return manifest

    def _bm25_index(self, manifest: Manifest) -> BM25Index:
        if self._bm25 is None:
            try:
                self._bm25 = BM25Index.load(self._cfg.bm25_path, manifest.bm25_sha256)
            except IndexerError as exc:
                raise IndexNotReadyError(f"{exc}. Re-index with force=true.") from exc
        return self._bm25

    # ---- artifacts used by the engine ----------------------------------------- #

    def load_graph(self) -> CodeGraph:
        """The persisted code graph (cached until the next index run)."""
        self._require_ready()
        if self._graph is None:
            try:
                self._graph = CodeGraph.load(self._cfg.graph_path, self._cfg)
            except (OSError, ValueError) as exc:
                raise IndexNotReadyError(f"Code graph unavailable: {exc}") from exc
        return self._graph

    def load_repo_map(self) -> RepoMap:
        """The persisted repo map (cached until the next index run)."""
        self._require_ready()
        if self._repo_map is None:
            try:
                self._repo_map = RepoMap.load(self._cfg.repo_map_path)
            except (OSError, ValueError) as exc:
                raise IndexNotReadyError(f"Repo map unavailable: {exc}") from exc
        return self._repo_map

    # ---- search ------------------------------------------------------------------ #

    def get_chunks(self, chunk_ids: Sequence[str]) -> dict[str, Chunk]:
        """Fetch chunks from Qdrant by chunk id (missing ids are simply absent)."""
        found: dict[str, Chunk] = {}
        step = self._cfg.qdrant_upsert_batch
        for start in range(0, len(chunk_ids), step):
            ids = [point_id_for_chunk_id(c) for c in chunk_ids[start : start + step]]
            with self._qlock:
                points = self._client.retrieve(self._cfg.qdrant_collection, ids=ids, with_payload=True, with_vectors=False)
            for point in points:
                chunk = Chunk.from_payload(point.payload or {})
                found[chunk.chunk_id] = chunk
        return found

    def search_dense(self, query: str, top_n: Optional[int] = None, *, _vector: Optional[list[float]] = None) -> list[ScoredChunk]:
        """Dense (cosine) search in Qdrant."""
        self._require_ready()
        limit = top_n or self._cfg.dense_top_n
        vector = _vector if _vector is not None else self._embedder.embed_query(query)
        with self._qlock:
            result = self._client.query_points(self._cfg.qdrant_collection, query=vector, limit=limit, with_payload=True)
        return [
            ScoredChunk(chunk=Chunk.from_payload(p.payload or {}), score=float(p.score), dense_rank=rank)
            for rank, p in enumerate(result.points, start=1)
        ]

    def search_bm25(self, query: str, top_n: Optional[int] = None) -> list[ScoredChunk]:
        """Sparse BM25 search with the code-aware tokenizer."""
        manifest = self._require_ready()
        hits = self._bm25_index(manifest).search(tokenize_query(query), top_n or self._cfg.bm25_top_n)
        chunks = self.get_chunks([cid for cid, _ in hits])
        return [
            ScoredChunk(chunk=chunks[cid], score=score, bm25_rank=rank)
            for rank, (cid, score) in enumerate(hits, start=1)
            if cid in chunks
        ]

    def search_hybrid(
        self,
        query: str,
        top_n: Optional[int] = None,
        dense_n: Optional[int] = None,
        bm25_n: Optional[int] = None,
    ) -> list[ScoredChunk]:
        """Dense + BM25 fused with RRF (``k = rrf_k``); returns the best ``top_n`` fused chunks.

        ``top_n`` defaults to ``rerank_candidates``. ``score`` is the RRF score;
        ``dense_rank``/``bm25_rank`` show where each list placed the chunk.
        """
        manifest = self._require_ready()
        dense = self.search_dense(query, dense_n or self._cfg.dense_top_n)
        sparse = self._bm25_index(manifest).search(tokenize_query(query), bm25_n or self._cfg.bm25_top_n)
        dense_rank = {s.chunk.chunk_id: s.dense_rank for s in dense}
        bm25_rank = {cid: rank for rank, (cid, _) in enumerate(sparse, start=1)}
        fused = rrf_fuse([[s.chunk.chunk_id for s in dense], [cid for cid, _ in sparse]], self._cfg.rrf_k)
        fused = fused[: top_n or self._cfg.rerank_candidates]
        known = {s.chunk.chunk_id: s.chunk for s in dense}
        missing = [cid for cid, _ in fused if cid not in known]
        known.update(self.get_chunks(missing))
        return [
            ScoredChunk(chunk=known[cid], score=score, dense_rank=dense_rank.get(cid), bm25_rank=bm25_rank.get(cid))
            for cid, score in fused
            if cid in known
        ]

    # ---- indexing ------------------------------------------------------------------ #

    def index(self, source: str, force: bool = False, progress: Optional[ProgressCallback] = None) -> IndexReport:
        """Index (or incrementally update) a repository. Raises ``IndexBusyError`` if one is running."""
        if not self._index_lock.acquire(blocking=False):
            raise IndexBusyError("Another indexing run is in progress.")
        self._indexing.set()
        try:
            return self._index_locked(source, force, _Progress(progress))
        finally:
            self._indexing.clear()
            self._index_lock.release()

    def _rebuild_reason(self, force: bool, root: Path) -> Optional[str]:
        """Why a full rebuild is needed (``None`` = incremental update is safe)."""
        manifest = self._manifest
        cfg = self._cfg
        if force:
            return "force requested"
        if manifest is None:
            return "no previous index"
        if manifest.version != MANIFEST_VERSION:
            return "manifest format changed"
        if manifest.state != "complete":
            return "previous indexing run did not finish"
        if manifest.embed_model != self._embedder.model_name:
            return f"embedding model changed ({manifest.embed_model} -> {self._embedder.model_name})"
        if manifest.embed_dim != cfg.embed_dim:
            return f"embedding dimension changed ({manifest.embed_dim} -> {cfg.embed_dim})"
        if manifest.doc_prefix != cfg.doc_prefix:
            return "document prefix changed"
        if manifest.chunker_fingerprint != chunker_fingerprint(cfg):
            return "chunking settings or version changed"
        if manifest.root != str(root):
            return "different repository root"
        with self._qlock:
            if not self._client.collection_exists(cfg.qdrant_collection):
                return "Qdrant collection missing"
            if self._client.count(cfg.qdrant_collection, exact=True).count != manifest.chunk_count:
                return "Qdrant and manifest disagree on the number of chunks"
        return None

    def _index_locked(self, source: str, force: bool, progress: _Progress) -> IndexReport:
        cfg = self._cfg
        timings: dict[str, float] = {}
        warnings: list[str] = []
        clock = time.perf_counter()

        def lap(label: str) -> None:
            nonlocal clock
            now = time.perf_counter()
            timings[label] = round(now - clock, 3)
            clock = now

        progress.update("resolving")
        resolved = resolve_source(source, cfg)
        lap("resolve")
        progress.update("discovering")
        discovery = discover_files(resolved.root, cfg)
        lap("discover")

        # ---- hash ---------------------------------------------------------------
        files: dict[str, SourceFile] = {}
        hashes: dict[str, str] = {}
        for i, source_file in enumerate(discovery.files):
            try:
                hashes[source_file.rel_path] = hash_file(source_file.abs_path)
                files[source_file.rel_path] = source_file
            except OSError as exc:
                warnings.append(f"unreadable, skipped: {source_file.rel_path} ({exc})")
            progress.update("hashing", (i + 1) / max(1, len(discovery.files)))
        lap("hash")

        reason = self._rebuild_reason(force, resolved.root)
        full = reason is not None
        if full:
            logger.info("Full rebuild: %s", reason)
        old_files = {} if full or self._manifest is None else self._manifest.files
        added = sorted(p for p in files if p not in old_files)
        removed = sorted(p for p in old_files if p not in files)
        changed = sorted(p for p in files if p in old_files and old_files[p].sha256 != hashes[p])
        unchanged = sorted(p for p in files if p in old_files and old_files[p].sha256 == hashes[p])
        counts = IndexCounts(
            added=len(added), updated=len(changed), removed=len(removed), unchanged=len(unchanged),
            skipped=len(discovery.skipped) + len(discovery.files) - len(files), files=len(files),
        )
        artifacts_present = self._cfg.graph_path.is_file() and self._cfg.repo_map_path.is_file()
        # A missing/mismatched BM25 file is repaired (re-tokenised from Qdrant) even if no source file changed.
        bm25_ok = full or (
            self._manifest is not None
            and self._cfg.bm25_path.is_file()
            and self._cached_sha256(self._cfg.bm25_path) == self._manifest.bm25_sha256
        )
        needs_store = full or bool(added or changed or removed) or not bm25_ok

        if not needs_store and artifacts_present:
            manifest = self._manifest
            assert manifest is not None
            counts.chunks, counts.nodes, counts.edges = manifest.chunk_count, manifest.graph_nodes, manifest.graph_edges
            progress.update("done", 1.0)
            return IndexReport(counts, manifest.name, manifest.root, manifest.commit, up_to_date=True, timings=timings, warnings=warnings)

        # ---- store phase (manifest flips to "building" first) ----------------------
        new_manifest = Manifest(
            state="building", source=source, root=str(resolved.root), name=resolved.name, commit=resolved.commit,
            embed_model=self._embedder.model_name, embed_dim=cfg.embed_dim, doc_prefix=cfg.doc_prefix,
            chunker_fingerprint=chunker_fingerprint(cfg), files={p: e for p, e in old_files.items()},
        )
        report = IndexReport(counts, resolved.name, str(resolved.root), resolved.commit, full_rebuild=full, rebuild_reason=reason, warnings=warnings)
        token_map: dict[str, list[str]] = {}
        to_embed: list[Chunk] = []
        reused: list[Chunk] = []
        stale_ids: list[str] = []

        if needs_store:
            self._write_manifest(new_manifest)
            if full:
                self._recreate_collection()
                self._bm25 = None
            else:
                token_map = self._load_token_map(old_files)
            chunker = CodeChunker(cfg)
            work = [p for p in added + changed]
            for i, path in enumerate(work):
                try:
                    chunked = chunker.chunk_file(files[path])
                except OSError as exc:
                    warnings.append(f"unreadable during chunking, skipped: {path} ({exc})")
                    files.pop(path, None)
                    counts.skipped += 1
                    if path in added:
                        added.remove(path)
                    else:  # it had been indexed before: its old chunks must go
                        changed.remove(path)
                        removed.append(path)
                    counts.added, counts.updated, counts.removed = len(added), len(changed), len(removed)
                    counts.files = len(files)
                    continue
                old_map = old_files[path].chunks if path in old_files else {}
                current = {c.chunk_id: c for c in chunked.chunks}
                stale_ids += [cid for cid in old_map if cid not in current]
                for chunk in chunked.chunks:
                    if old_map.get(chunk.chunk_id) == hash_text(chunk.embedding_text):
                        reused.append(chunk)
                    else:
                        to_embed.append(chunk)
                new_manifest.files[path] = FileEntry(
                    sha256=chunked.sha256, language=chunked.language,
                    chunks={c.chunk_id: hash_text(c.embedding_text) for c in chunked.chunks},
                )
                if chunked.warnings:
                    warnings.extend(f"{path}: {w}" for w in chunked.warnings)
                progress.update("chunking", (i + 1) / max(1, len(work)))
            for path in removed:
                stale_ids += list(old_files[path].chunks)
                new_manifest.files.pop(path, None)
            lap("chunk")

            self._delete_chunks(stale_ids)
            report.chunks_deleted = len(stale_ids)
            self._embed_and_upsert(to_embed, progress)
            report.chunks_embedded = len(to_embed)
            lap("embed")
            self._refresh_payloads(reused)
            report.chunks_reused = len(reused)
            progress.update("storing", 1.0)
            lap("store")

            # ---- BM25 over the full final corpus ------------------------------------
            progress.update("bm25")
            self._bm25 = self._build_bm25(new_manifest, token_map, to_embed)
            new_manifest.bm25_sha256 = self._bm25.save(cfg.bm25_path)
            new_manifest.bm25_chunk_count = len(self._bm25)
            new_manifest.chunk_count = sum(len(e.chunks) for e in new_manifest.files.values())
            lap("bm25")
        else:
            new_manifest = self._manifest  # type: ignore[assignment]  # artifacts only; stores untouched

        # ---- graph + repo map (always rebuilt from the full file set) -------------------
        progress.update("graph")
        graph = GraphBuilder(cfg).build(resolved.root, list(files.values()))
        graph.save(cfg.graph_path)
        lap("graph")
        progress.update("repo_map")
        repo_map = build_repo_map(resolved.root, list(files.values()), graph, cfg, name=resolved.name,
                                  commit=resolved.commit, discovery_truncated=discovery.truncated)
        repo_map.save(cfg.repo_map_path)
        lap("repo_map")

        new_manifest.graph_nodes, new_manifest.graph_edges = graph.node_count, graph.edge_count
        new_manifest.skipped_files = counts.skipped
        new_manifest.state = "complete"
        self._write_manifest(new_manifest)
        self._graph, self._repo_map = graph, repo_map
        counts.chunks, counts.nodes, counts.edges = new_manifest.chunk_count, graph.node_count, graph.edge_count
        report.timings = timings
        progress.update("done", 1.0)
        logger.info("Indexed %s: %s", resolved.name, counts.model_dump())
        return report

    # ---- store helpers ---------------------------------------------------------------- #

    def _recreate_collection(self) -> None:
        cfg = self._cfg
        with self._qlock:
            if self._client.collection_exists(cfg.qdrant_collection):
                self._client.delete_collection(cfg.qdrant_collection)
            self._client.create_collection(
                cfg.qdrant_collection,
                vectors_config=qmodels.VectorParams(size=cfg.embed_dim, distance=qmodels.Distance.COSINE),
            )

    def _delete_chunks(self, chunk_ids: Sequence[str]) -> None:
        step = self._cfg.qdrant_upsert_batch
        for start in range(0, len(chunk_ids), step):
            ids = [point_id_for_chunk_id(c) for c in chunk_ids[start : start + step]]
            with self._qlock:
                self._client.delete(self._cfg.qdrant_collection, points_selector=qmodels.PointIdsList(points=ids))

    def _embed_and_upsert(self, chunks: Sequence[Chunk], progress: _Progress) -> None:
        cfg = self._cfg
        step = cfg.embed_batch_size
        for start in range(0, len(chunks), step):
            batch = chunks[start : start + step]
            vectors = self._embedder.embed_documents([c.embedding_text for c in batch])
            if len(vectors) != len(batch):
                raise EmbeddingError(f"Embedder returned {len(vectors)} vectors for {len(batch)} chunks")
            for vector in vectors:
                if len(vector) != cfg.embed_dim:
                    raise EmbeddingError(
                        f"Embedding model {self._embedder.model_name!r} returned {len(vector)}-dimensional vectors but "
                        f"embed_dim is {cfg.embed_dim}. Set RAG_EMBED_DIM={len(vector)} and re-index with force."
                    )
            points = [qmodels.PointStruct(id=c.point_id, vector=v, payload=c.to_payload()) for c, v in zip(batch, vectors)]
            with self._qlock:
                self._client.upsert(cfg.qdrant_collection, points=points)
            progress.update("embedding", min(1.0, (start + len(batch)) / max(1, len(chunks))))
        if not chunks:
            progress.update("embedding", 1.0)

    def _refresh_payloads(self, chunks: Sequence[Chunk]) -> None:
        """Re-write payloads of chunks that keep their vector (line numbers may have moved)."""
        for chunk in chunks:
            with self._qlock:
                self._client.set_payload(self._cfg.qdrant_collection, payload=chunk.to_payload(), points=[chunk.point_id])

    def _load_token_map(self, old_files: dict[str, FileEntry]) -> dict[str, list[str]]:
        """Tokens of the previous corpus (empty if the BM25 file cannot be trusted)."""
        manifest = self._manifest
        try:
            return BM25Index.load(self._cfg.bm25_path, manifest.bm25_sha256 if manifest else None).token_map()
        except IndexerError as exc:
            logger.warning("Previous BM25 corpus unusable (%s); re-tokenising from Qdrant", exc)
            return {}

    def _build_bm25(
        self,
        manifest: Manifest,
        token_map: dict[str, list[str]],
        embedded: Sequence[Chunk],
    ) -> BM25Index:
        """Build the BM25 index over every chunk in ``manifest``.

        Chunks that were (re-)embedded this run are tokenised fresh. All other
        chunks keep their previous tokens: their chunk id *and* embedding-text
        hash are unchanged, so the tokens are too. Anything still missing
        (e.g. a lost BM25 file) is re-tokenised from the text stored in Qdrant.
        """
        fresh = {c.chunk_id: tokenize_code(c.embedding_text) for c in embedded}
        ordered: list[str] = []
        for path in sorted(manifest.files):
            ordered.extend(manifest.files[path].chunks)
        tokens: dict[str, list[str]] = {}
        missing: list[str] = []
        for cid in ordered:
            if cid in fresh:
                tokens[cid] = fresh[cid]
            elif cid in token_map:
                tokens[cid] = token_map[cid]
            else:
                missing.append(cid)
        if missing:
            logger.info("Re-tokenising %d chunks from Qdrant", len(missing))
            for cid, chunk in self.get_chunks(missing).items():
                tokens[cid] = tokenize_code(chunk.embedding_text)
        unresolved = [cid for cid in ordered if cid not in tokens]
        if unresolved:
            raise IndexerError(f"{len(unresolved)} chunks could not be tokenised for BM25")
        return BM25Index(ordered, [tokens[c] for c in ordered])


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def _make_embedder(cfg: Settings, offline: bool) -> Embedder:
    return HashingEmbedder(cfg.embed_dim) if offline else OllamaEmbedder(cfg)


def _main() -> None:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--offline", action="store_true", help="Use the non-semantic HashingEmbedder (no Ollama)")
    parser = argparse.ArgumentParser(description="Index a repository and search it (no API server).")
    sub = parser.add_subparsers(dest="command", required=True)
    p_index = sub.add_parser("index", parents=[common], help="Index or incrementally update a repository")
    p_index.add_argument("source")
    p_index.add_argument("--force", action="store_true")
    p_search = sub.add_parser("search", parents=[common], help="Search the current index")
    p_search.add_argument("query")
    p_search.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default="hybrid")
    p_search.add_argument("--top-n", type=int, default=8)
    sub.add_parser("status", parents=[common], help="Show index status and consistency")
    args = parser.parse_args()

    cfg = get_settings()
    configure_logging(cfg)
    with Indexer(cfg, _make_embedder(cfg, args.offline)) as indexer:
        if args.command == "index":
            report = indexer.index(args.source, args.force, lambda stage, frac: logger.info("[%3.0f%%] %s", frac * 100, stage))
            logger.info("Counts: %s", report.counts.model_dump())
            logger.info("Embedded %d, reused %d, deleted %d chunks; full rebuild: %s (%s); up to date: %s",
                        report.chunks_embedded, report.chunks_reused, report.chunks_deleted, report.full_rebuild, report.rebuild_reason, report.up_to_date)
            logger.info("Timings: %s", report.timings)
        elif args.command == "status":
            logger.info("Stats: %s", indexer.stats())
            logger.info("Problems: %s", indexer.check_consistency() or "none")
        else:
            search = {"dense": indexer.search_dense, "bm25": indexer.search_bm25, "hybrid": indexer.search_hybrid}[args.mode]
            for hit in search(args.query, args.top_n):
                logger.info("%.4f d=%s b=%s %s:%d-%d %s", hit.score, hit.dense_rank, hit.bm25_rank,
                            hit.chunk.file_path, hit.chunk.start_line, hit.chunk.end_line, hit.chunk.node_id)


if __name__ == "__main__":
    _main()