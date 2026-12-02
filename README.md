

# ASTra — AI-Powered Codebase Intelligence

ASTra is a local-first **Code Graph-RAG system** that helps developers understand large codebases through natural-language queries. It combines AST-based code analysis, graph traversal, and hybrid retrieval to provide context-aware answers with source citations.

## Features

- **Multi-language parsing:** Extracts functions, classes, imports, and calls using Tree-sitter.
- **Code graph:** Builds a directed graph of code entities and their relationships.
- **Hybrid retrieval:** Combines dense vector search and BM25 using Reciprocal Rank Fusion (RRF).
- **Graph-aware context:** Expands retrieved results using code relationships.
- **Intelligent routing:** Handles repository-level (macro) and implementation-level (micro) questions.
- **Reranking:** Uses FlashRank to improve retrieval relevance.
- **Local LLM inference:** Uses Ollama for embeddings and answer generation.
- **Incremental indexing:** Avoids reprocessing unchanged files.
- **FastAPI backend:** Provides REST and streaming query endpoints.

## Architecture

```text
          Source Code / Git Repository
                     |
                  Ingestion
                     |
              Tree-sitter Parsing
                     |
             AST & Code Extraction
                     |
              Code Graph Builder
                     |
          +----------+----------+
          |                     |
      Qdrant                 BM25 Index
   Vector Search           Keyword Search
          |                     |
          +----------+----------+
                     |
              RRF Fusion
                     |
                Reranking
                     |
              Graph Expansion
                     |
             Context Builder
                     |
              Ollama LLM
                     |
          Answer + Source Citations
```

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python |
| Parsing | Tree-sitter |
| Graph | NetworkX |
| Vector Database | Qdrant |
| Keyword Search | BM25 |
| Embeddings & LLM | Ollama |
| Reranking | FlashRank |
| Backend | FastAPI |
| Validation | Pydantic |

## Supported Languages

- Python
- JavaScript
- TypeScript
- TSX
- Go

## Project Structure

```text
ASTra/
├── core/
│   ├── ingestor.py
│   ├── languages.py
│   ├── models.py
│   ├── graph_builder.py
│   ├── indexer.py
│   ├── repo_map.py
│   ├── context.py
│   └── rag_engine.py
├── config.py
├── main.py
├── repos/
├── index_store/
├── qdrant_local/
└── README.md
```

## Getting Started

**Prerequisites:** Python 3.10+, Git, and [Ollama](https://ollama.com/).

1. Clone the repository:

   ```bash
   git clone https://github.com/TanvikaOjha/ASTra.git
   cd ASTra
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

3. Install the project dependencies.

4. Pull the required Ollama models:

   ```bash
   ollama pull qwen2.5-coder:7b
   ollama pull nomic-embed-text
   ```

5. Start the API:

   ```bash
   uvicorn main:app --host 127.0.0.1 --port 8000
   ```

   API documentation: `http://127.0.0.1:8000/docs`

> **Note:** Populate `requirements.txt` with the project's dependencies before using `pip install -r requirements.txt`.

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/index` | Index a repository |
| GET | `/index` | List indexing jobs |
| GET | `/index/{job_id}` | Check indexing status |
| POST | `/query` | Query a codebase |
| POST | `/query/stream` | Stream query responses |

### Example

Index a repository:

```bash
curl -X POST http://127.0.0.1:8000/index \
  -H "Content-Type: application/json" \
  -d '{"source": "/path/to/repository"}'
```

Ask a question:

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Explain the authentication flow"}'
```

## Design Philosophy

ASTra aims to make codebase exploration more structured, explainable, and efficient by combining:

- Structural understanding through ASTs.
- Relationship discovery through code graphs.
- Semantic understanding through vector retrieval.
- Reliable context selection through hybrid search and reranking.
- Traceable answers through source citations.

---

**ASTra — Understand codebases, not just code.**

