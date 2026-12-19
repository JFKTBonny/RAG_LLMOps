# RAG MLOps Learning Project

A hands-on RAG (retrieval-augmented generation) project in two parts:

1. **Lessons** (`rag_01` … `rag_08`): small standalone scripts, one concept each:
   embeddings, generation, chunking, retrieval, reranking, query transformations, evaluation.
2. **`rag_project` package**: the same ideas assembled into a production-style
   service, with a persistent index, an HTTP API, evaluation in CI and Docker.

Everything runs locally and for free: [Ollama](https://ollama.com) for the LLM,
ChromaDB for vectors, sentence-transformers for embeddings and reranking.

**New here? Start with [LEARNING_GUIDE.md](LEARNING_GUIDE.md).** It explains what RAG is, what every
file does, and the order to work through the lessons and the production pipeline.

## Architecture

```text
                 ┌──────────── offline: rag ingest ────────────┐
 data/*.txt|md|pdf → load → section-aware chunking → embed → Chroma (persistent, .chroma/)
                     (only new/changed files are re-embedded)

                 ┌──────────── online: rag serve / rag ask ─────────────────────────┐
 question → validate → dense search (Chroma) ┐
                     → BM25 keyword search   ┴→ RRF fusion → cross-encoder rerank
          → relevance threshold ── nothing relevant? → "I don't have that information" (no LLM call)
          → versioned prompt (prompts/answer_v1.txt) → Ollama → answer + [n] citations + sources

                 ┌──────────── quality: rag eval ──────────────┐
 eval/golden.jsonl → hit rate · MRR · answer accuracy · refusal accuracy · latency → eval/reports/*.json
```

| Production concern | How it is handled |
|---|---|
| Startup cost | Embeddings persist in Chroma; ingestion is incremental (file hashes) |
| Retrieval quality | Hybrid dense + BM25, Reciprocal Rank Fusion, cross-encoder reranking |
| Hallucination | Relevance threshold, grounded prompt with citations, refusal path, optional LLM judge |
| Traceability | Every answer reports its sources, model, prompt version, stage timings and token usage |
| Index/model drift | The index records its embedding model; a mismatch is refused (`rag ingest --rebuild`) |
| Config | Environment variables / `.env` (`RAG_*`), see `src/rag_project/config.py` |
| Reliability | LLM timeouts, retries with backoff, `503` when Ollama is down, input validation |
| Observability | Structured logs (JSON with `RAG_LOG_JSON=true`), request IDs, `/health` |
| Regressions | Golden dataset + `rag eval`; CI fails if retrieval hit rate drops |
| Deployment | Dockerfile with models baked in, docker-compose with Ollama |

## Repository structure

```text
.
├── README.md
├── LEARNING_GUIDE.md                 # learning lab map: RAG purpose, every file explained, study order
├── ROADMAP.md                        # next steps toward production-ready
├── pyproject.toml                    # package metadata, dependencies, `rag` command, pytest/ruff config
├── requirements.txt                  # shortcut for `pip install -e .`
├── requirements-freeze.txt           # exact versions of a working CPU-only install
├── Dockerfile                        # API image (CPU torch, models baked in, non-root)
├── docker-compose.yml                # production layout: Ollama + model pull + API
├── docker-compose.host-ollama.yml    # local-dev override: API only, uses the host's Ollama
├── .dockerignore
├── .env.example                      # example RAG_* settings; copy to .env
├── .gitignore
├── .github/
│   └── workflows/
│       └── ci.yml                    # lint, unit tests, retrieval quality gate, docker build
├── data/                             # the corpus: everything here gets indexed
│   ├── company_doc.pdf
│   ├── company_handbook.txt
│   └── sdlc_handbook.txt
├── eval/
│   ├── golden.jsonl                  # evaluation questions with expected sources/answers
│   └── reports/                      # eval results, one JSON per run (git-ignored)
├── src/
│   └── rag_project/
│       ├── __init__.py
│       ├── config.py                 # settings (env vars / .env)
│       ├── models.py                 # Chunk, RetrievedChunk, Answer data objects
│       ├── loaders.py                # read .txt/.md/.pdf files (PDF page numbers kept)
│       ├── chunking.py               # section-aware chunking with contextual headers
│       ├── embeddings.py             # embedding model wrapper
│       ├── store.py                  # Chroma vector store + BM25 keyword index
│       ├── ingestion.py              # incremental indexing (file hashes)
│       ├── retrieval.py              # RRF fusion + cross-encoder reranking
│       ├── llm.py                    # Ollama client (timeouts, retries, health)
│       ├── prompts.py                # prompt loading and context formatting
│       ├── prompts/
│       │   ├── answer_v1.txt         # versioned answer prompt
│       │   └── faithfulness_v1.txt   # versioned LLM-judge prompt
│       ├── pipeline.py               # the RAG pipeline
│       ├── evaluation.py             # offline evaluation + reports
│       ├── logging_utils.py          # text/JSON logging, stage timers
│       ├── api.py                    # FastAPI service
│       └── cli.py                    # `rag` command
├── tests/                            # unit tests (fakes, no models or Ollama needed)
│   ├── conftest.py
│   ├── test_api.py
│   ├── test_chunking.py
│   ├── test_config.py
│   ├── test_evaluation.py
│   ├── test_ingestion.py
│   ├── test_pipeline.py
│   └── test_retrieval.py
├── notes.txt                         # personal RAG study notes
├── test_embeddings.py                # lesson 0: embedding similarity demo
├── rag_01_embeddings_and_vectorstore.py
├── rag_02_generation_with_llm.py
├── rag_03_chunking_strategies.py
├── rag_04_retrieval_techniques.py
├── rag_05_reranking.py
├── rag_06_query_transformations.py
├── rag_07_evaluation.py
└── rag_08_full_pipeline.py           # lessons 1–8; lesson 8 uses the rag_project package
```

Created locally and not committed: `.venv/` (virtualenv), `.chroma/` (the vector index), `.env`.

## Quick start (local)

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional: CPU-only torch, much smaller
pip install -r requirements.txt          # = pip install -e .  (add ".[dev]" for tests)

ollama serve &                           # if Ollama isn't already running as a service
ollama pull llama3.2

rag ingest                               # build the index (re-run after changing data/)
rag ask "How many vacation days do I get?"
rag chat                                 # interactive
rag serve                                # API on http://127.0.0.1:8000, docs at /docs
```

Example API call:

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question": "When are production deployments allowed?"}'
```

## Quick start (Docker)

```bash
docker compose up --build      # starts Ollama, pulls the model, indexes data/, serves on :8000
```

This is the production layout: Ollama and the API are separate services, and the API
finds Ollama through `RAG_OLLAMA_HOST`. To skip the containerised Ollama and its model
download during local development, use the Ollama installed on your machine (Linux):

```bash
docker compose -f docker-compose.yml -f docker-compose.host-ollama.yml up --build api
```

## Evaluation

```bash
rag eval --retrieval-only      # retrieval metrics only, no LLM (fast; what CI runs)
rag eval                       # full run: answers, refusals, latency
rag eval --judge               # plus LLM-judge faithfulness (slow; small models judge poorly)
```

Each run prints per-question results and writes `eval/reports/eval_<mode>_<timestamp>.json`
with the metrics and the configuration that produced them. To try a change (prompt,
chunk size, model), run the evaluation before and after and compare the reports. For
example, `RAG_CHUNK_SIZE=150 rag ingest --rebuild && rag eval`.

To change the prompt, add `src/rag_project/prompts/answer_v2.txt` and run with
`RAG_PROMPT_VERSION=v2`. Old versions stay available for comparison.

## Development

```bash
pip install -e ".[dev]"
pytest              # unit tests, a few seconds, no models or Ollama needed
ruff check src tests
```

## Lessons

The numbered scripts stay small so each concept can be followed in isolation:

```bash
python rag_01_embeddings_and_vectorstore.py
python rag_08_full_pipeline.py     # uses the rag_project package
```

`requirements-freeze.txt` pins the exact versions of a working CPU-only install.
