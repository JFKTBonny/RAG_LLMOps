# Learning Guide: RAG from Scratch to Production

This guide is the map of the lab. It explains:

1. [What RAG is and why it exists](#1-what-rag-is-and-why-it-exists)
2. [The RAG pipeline, stage by stage](#2-the-rag-pipeline-stage-by-stage)
3. [What every file and directory does](#3-what-every-file-and-directory-does)
4. [The learning path: the order to follow](#4-the-learning-path-the-order-to-follow)
5. [From lesson to production: where each idea lives](#5-from-lesson-to-production-where-each-idea-lives)
6. [Exercises to go further](#6-exercises-to-go-further)
7. [Glossary](#7-glossary)

---

## 1. What RAG is and why it exists

A large language model (LLM) only knows what was in its training data. It has never
seen your company handbook. It doesn't know about anything that changed after training.
And when it doesn't know something, it often makes up a confident answer (a *hallucination*).

**Retrieval-Augmented Generation (RAG)** fixes this without retraining the model:

> Before asking the LLM, **find** the passages of your own documents that are relevant
> to the question, and **paste them into the prompt** with an instruction: "answer
> using only this context".

```text
Question ──► Retrieve relevant passages ──► Prompt = instructions + passages + question ──► LLM ──► Answer
               from YOUR documents                                                            (grounded,
                                                                                              with sources)
```

What RAG gives you:

| Problem with a plain LLM | How RAG solves it |
|---|---|
| Doesn't know private data | Your documents are searched at question time |
| Knowledge frozen at training time | Update the documents, and answers change immediately |
| Hallucinates when unsure | Instructed to answer only from context, or say "I don't know" |
| Can't show where an answer came from | Every answer comes with the passages it used (citations) |
| Fine-tuning is costly and slow | No training: just indexing, which is cheap and fast |

The mental model: **retrieval finds the evidence; generation writes the answer from that evidence.**
Most of the quality of a RAG system comes from the retrieval half. If the right passage
isn't found, even the best LLM can't answer correctly.

---

## 2. The RAG pipeline, stage by stage

A RAG system has two phases. **Offline**, you prepare the documents once, and again
whenever they change. **Online**, you answer each question.

```text
OFFLINE (indexing)                                     ONLINE (answering a question)
──────────────────                                     ─────────────────────────────
 1. Ingest     load files (txt, pdf...)                 6. Query      validate (and optionally rewrite) the question
      │                                                       │
 2. Chunk      split into small passages                7. Retrieve   dense (embeddings) + sparse (BM25) search
      │                                                       │
 3. Embed      turn each chunk into a vector            8. Fuse       merge both result lists (RRF)
      │                                                       │
 4. Store      save vectors in a vector database        9. Rerank     re-score the top candidates precisely
      │                                                       │
 5. Index      also build a keyword (BM25) index       10. Prompt     instructions + top passages + question
                                                              │
                                                       11. Generate   the LLM writes the answer, with citations
                                                              │
QUALITY (continuous)                                   12. Respond    answer + sources + timings
────────────────────
13. Evaluate  run test questions, measure retrieval and answer quality
14. Monitor   logs, latency, health; re-evaluate after every change
```

| # | Stage | What happens | Why it matters |
|---|---|---|---|
| 1 | **Ingest** | Read documents from files, PDFs, databases or APIs | Garbage in, garbage out: text extraction quality matters |
| 2 | **Chunk** | Split documents into passages of ~50–300 words | Too big: noisy context. Too small: lost meaning |
| 3 | **Embed** | An embedding model turns text into a vector of numbers | Similar meanings give nearby vectors, so search works by meaning |
| 4 | **Store** | Save vectors in a vector database (here ChromaDB) | Fast nearest-neighbour search over many chunks |
| 5 | **Index** | Build a keyword index (BM25) too | Catches exact terms embeddings miss: names, codes, numbers |
| 6 | **Query** | Clean, validate, maybe rewrite the question | Bad input gives bad retrieval |
| 7 | **Retrieve** | Get the top-k chunks by meaning and by keywords | Casts a wide net so the right chunk is among the candidates |
| 8 | **Fuse** | Combine both rankings (Reciprocal Rank Fusion) | Chunks found by both methods rise to the top |
| 9 | **Rerank** | A cross-encoder reads question + chunk together and re-scores | Much more precise than embeddings alone; also drops irrelevant chunks |
| 10 | **Prompt** | Build the prompt from instructions, numbered passages and the question | The instructions control grounding, citations and refusals |
| 11 | **Generate** | The LLM (here llama3.2 via Ollama) writes the answer | Should only use the context, and say "I don't know" otherwise |
| 12 | **Respond** | Return answer, sources, timings, token usage | Users can verify answers; operators can debug |
| 13 | **Evaluate** | Measure hit rate, MRR, answer accuracy, refusals | Without numbers, you can't tell whether a change helped |
| 14 | **Monitor** | Structured logs, health checks, latency | Production systems fail; you need to see how and when |

---

## 3. What every file and directory does

### Learning material

| Path | What it is |
|---|---|
| `notes.txt` | Your study notes: RAG definition, pipeline steps, local AI stack |
| `test_embeddings.py` | **Lesson 0.** Shows that embeddings capture meaning: "car" is close to "vehicle", far from "banana" |
| `rag_01_embeddings_and_vectorstore.py` | **Lesson 1.** Embed 5 sentences, store them in ChromaDB, search by meaning |
| `rag_02_generation_with_llm.py` | **Lesson 2.** Add the LLM: retrieved chunks + question go into a prompt, and Ollama answers. This completes the basic RAG loop |
| `rag_03_chunking_strategies.py` | **Lesson 3.** Load a real PDF and compare fixed-size, paragraph and sliding-window chunking |
| `rag_04_retrieval_techniques.py` | **Lesson 4.** Dense (embeddings) vs sparse (BM25 keywords) vs hybrid retrieval, on questions with vocabulary mismatches |
| `rag_05_reranking.py` | **Lesson 5.** Retrieve wide, then rerank with a cross-encoder or with the LLM, to pick the best few chunks |
| `rag_06_query_transformations.py` | **Lesson 6.** Improve the question before searching: multi-query, HyDE (hypothetical answer), step-back questions |
| `rag_07_evaluation.py` | **Lesson 7.** Measure quality: context precision, context recall, faithfulness, answer relevance |
| `rag_08_full_pipeline.py` | **Lesson 8.** Interactive assistant built on the production `rag_project` package. This is where the lessons meet production |
| `LEARNING_GUIDE.md` | This file |
| `README.md` | Project overview, architecture, how to run everything |

### The knowledge base and its tests

| Path | What it is |
|---|---|
| `data/` | **The corpus.** Every `.txt`, `.md` and `.pdf` here is indexed by `rag ingest`. Add a file, re-run ingest, and the assistant knows it |
| `data/company_handbook.txt` | TechCorp HR handbook: onboarding, leave, remote work, benefits, security |
| `data/sdlc_handbook.txt` | TechCorp engineering handbook: Scrum, Git, code review, CI/CD, incidents, releases |
| `data/company_doc.pdf` | A 19-page PDF (a hydrography data-model document): practice material for PDF extraction, and a realistic "unrelated document" that retrieval has to ignore |
| `eval/golden.jsonl` | **Golden dataset.** Test questions with the source and text where the answer is, plus questions that must be declined |
| `eval/reports/` | One JSON report per `rag eval` run, with metrics and the config that produced them (git-ignored) |

### The production package: `src/rag_project/`

Listed in the order data flows through them:

| File | Pipeline stage | What it does |
|---|---|---|
| `config.py` | (all) | Every setting (models, chunk size, top-k, thresholds, paths) in one place, overridable with `RAG_*` environment variables or a `.env` file |
| `models.py` | (all) | Data objects passed between stages: `Chunk`, `RetrievedChunk`, `Answer` |
| `loaders.py` | 1. Ingest | Finds supported files in `data/` and reads them; PDFs are read page by page so page numbers can be cited |
| `chunking.py` | 2. Chunk | Splits at section headings, packs whole sentences into chunks with overlap, and prefixes each chunk with `[file — Section]` |
| `embeddings.py` | 3. Embed | Wraps the sentence-transformers embedding model, loaded only when first needed |
| `store.py` | 4–5. Store + Index | ChromaDB on disk (`.chroma/`) for vectors, plus an in-memory BM25 keyword index. Refuses to mix embedding models |
| `ingestion.py` | 1–5 orchestrated | Incremental indexing: new files are added, changed files re-indexed, deleted files removed, unchanged files skipped (by file hash) |
| `retrieval.py` | 7–9. Retrieve, Fuse, Rerank | Hybrid search, Reciprocal Rank Fusion, cross-encoder reranking with a minimum relevance score |
| `prompts/answer_v1.txt` | 10. Prompt | The answer prompt: grounding rules, citations `[1]`, the refusal sentence, prompt-injection guard |
| `prompts/faithfulness_v1.txt` | 13. Evaluate | The LLM-as-judge prompt that scores whether an answer is supported by its context |
| `prompts.py` | 10. Prompt | Loads a prompt by version (`RAG_PROMPT_VERSION`) and formats numbered context passages |
| `llm.py` | 11. Generate | Ollama client with timeouts, retries with backoff, clear errors, and a health check |
| `pipeline.py` | 6–12 orchestrated | `RAGPipeline.ask()`: validate → retrieve → rerank → decline early or generate → return answer with sources, timings, tokens |
| `evaluation.py` | 13. Evaluate | Runs the golden dataset; computes hit rate, MRR, candidate recall, answer accuracy, refusal accuracy, latency |
| `logging_utils.py` | 14. Monitor | Human-readable or JSON logs; `timed()` measures each stage |
| `api.py` | Serving | FastAPI service: `POST /ask`, `POST /ingest`, `GET /health`, request IDs, error codes (422 bad input, 503 LLM down) |
| `cli.py` | Serving | The `rag` command: `ingest`, `ask`, `chat`, `eval`, `serve` |
| `__init__.py` | (package) | Package entry point; heavy libraries are imported only when needed |

### Tests: `tests/`

| File | What it checks |
|---|---|
| `conftest.py` | Shared fixtures: fake embedder, fake reranker and fake LLM, so tests run in seconds with no models |
| `test_chunking.py` | Headings detected, chunk size respected, sentences never cut, overlap, page numbers |
| `test_retrieval.py` | RRF fusion ordering, tokenizer |
| `test_ingestion.py` | Incremental indexing: add, skip unchanged, re-index changed, remove deleted, model mismatch refused |
| `test_pipeline.py` | Answers carry sources; irrelevant questions declined without calling the LLM; input validation; prompts |
| `test_api.py` | HTTP endpoints and status codes, including 503 when the LLM is down |
| `test_evaluation.py` | Golden dataset is valid; metrics computed correctly |
| `test_config.py` | Environment variables override settings |

### Operations and packaging

| Path | What it does |
|---|---|
| `pyproject.toml` | Package definition: dependencies, the `rag` command, pytest and ruff (linter) settings |
| `requirements.txt` | Shortcut: `pip install -r requirements.txt` installs the package in editable mode |
| `requirements-freeze.txt` | Exact versions of a known-good CPU-only install, for reproducible environments |
| `.env.example` | Template for local settings; copy to `.env` |
| `Dockerfile` | Builds the API image: CPU PyTorch, models baked in, non-root user, health check, ingests on start |
| `.dockerignore` | Keeps the venv, index and caches out of the image |
| `docker-compose.yml` | Production layout: an Ollama container, a one-shot model pull, and the API |
| `docker-compose.host-ollama.yml` | Local-dev override: run only the API container against the Ollama on your machine |
| `.github/workflows/ci.yml` | CI on every push and pull request: lint + unit tests, a **retrieval quality gate** (fails if hit rate drops), Docker build |
| `.gitignore` | Keeps `.venv/`, `.chroma/`, `.env`, eval reports and build output out of git |

Created on your machine, never committed: `.venv/` (Python environment), `.chroma/` (the vector index).

---

## 4. The learning path: the order to follow

Work through the steps in order. Each one adds one idea on top of the previous ones.
For every step: **read the code first, predict the output, run it, then do the exercise.**

### Step 0: Setup (once)

```bash
cd ~/Devops/RAG_LLMOps
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only, much smaller
pip install -e ".[dev]"
ollama serve &            # skip if Ollama already runs as a service
ollama pull llama3.2
```

### Part A: The fundamentals (lessons)

| Step | Run | Learn | Checkpoint: you can explain… |
|---|---|---|---|
| A0 | `python test_embeddings.py` | Embeddings and cosine similarity | why "car" and "automobile" score close to 1, and "banana" doesn't |
| A1 | `python rag_01_embeddings_and_vectorstore.py` | Vector store, semantic search | how a question finds a sentence that shares no words with it |
| A2 | `python rag_02_generation_with_llm.py` | Retrieval + generation = RAG | what the prompt contains and why the model says "I don't have that information" for the employee-count question |
| A3 | `python rag_03_chunking_strategies.py` | Chunking strategies | the trade-off between chunk size, overlap and meaning |
| A4 | `python rag_04_retrieval_techniques.py` | Dense vs sparse vs hybrid | when BM25 beats embeddings (exact terms) and the other way round (synonyms) |
| A5 | `python rag_05_reranking.py` | Two-stage retrieval: wide net, then rerank | why a cross-encoder is more precise but too slow to search everything |
| A6 | `python rag_06_query_transformations.py` | Multi-query, HyDE, step-back | how rewriting a vague question improves retrieval |
| A7 | `python rag_07_evaluation.py` | Precision, recall, faithfulness, relevance | why you need numbers to compare two RAG setups |
| A8 | `python rag_08_full_pipeline.py` | All of it, assembled | try `debug How many vacation days?` and read the sources and timings |

### Part B: The production pipeline (package)

Follow the pipeline in the order data flows. For each step, open the files listed and
run the command.

| Step | Read | Run | What to notice |
|---|---|---|---|
| B1. Configuration | `config.py`, `.env.example` | `RAG_TOP_N=5 rag ask "What is the deployment window?"` | Behaviour changes without touching code |
| B2. Ingest + chunk | `loaders.py`, `chunking.py` | `rag ingest` | 3 documents become ~86 chunks; each starts with `[file — Section]` |
| B3. Incremental indexing | `ingestion.py`, `store.py` | `rag ingest` again, then edit a line in `data/company_handbook.txt` and run it once more | Unchanged files are skipped; only the edited file is re-embedded |
| B4. Retrieval + fusion + rerank | `retrieval.py` | `rag ask --json "How long is parental leave?"` | Look at `sources[].score`: these are reranker scores; low ones were filtered out |
| B5. Prompt + generation | `prompts/answer_v1.txt`, `prompts.py`, `llm.py` | `rag ask "How many reviewers does a PR need?"` | The two handbooks disagree, and the answer should cite both |
| B6. Refusals | `pipeline.py` (`ask`) | `rag ask "Is there free parking?"` | Declined in ~0.3 s *without* calling the LLM: nothing passed the relevance threshold |
| B7. Evaluation | `evaluation.py`, `eval/golden.jsonl` | `rag eval --retrieval-only`, then `rag eval` | hit rate, MRR, answer accuracy, refusal accuracy, latency, and a JSON report in `eval/reports/` |
| B8. Serving | `api.py`, `cli.py` | `rag serve`, then open http://127.0.0.1:8000/docs | Try `/ask` from the browser; notice the `x-request-id` header |
| B9. Failure handling | `llm.py` | stop Ollama, then call `/health` and `/ask` | `degraded` health and HTTP 503, not a crash |
| B10. Observability | `logging_utils.py` | `RAG_LOG_JSON=true rag serve` | One JSON log line per request, with timings per stage |
| B11. Tests | `tests/` | `pytest` and `ruff check src tests` | 39 tests in ~3 s, no models needed, thanks to fakes |
| B12. Containers | `Dockerfile`, `docker-compose*.yml` | `docker compose -f docker-compose.yml -f docker-compose.host-ollama.yml up --build api` | The same service, now reproducible anywhere |
| B13. CI/CD | `.github/workflows/ci.yml` | push a branch to GitHub | Lint, tests, retrieval quality gate and Docker build on every change |

When you finish Part B, you have walked the full pipeline from section 2, stages 1 to 14.

---

## 5. From lesson to production: where each idea lives

| Concept | Lesson (simple version) | Production version | What production adds |
|---|---|---|---|
| Embeddings | `test_embeddings.py`, `rag_01` | `embeddings.py` | Normalised vectors, batching, lazy loading |
| Vector store | `rag_01` (in memory, rebuilt every run) | `store.py` (on disk) | Persistence, upserts, model-mismatch protection |
| Chunking | `rag_03` (fixed / paragraph / window) | `chunking.py` | Section-aware, never cuts sentences, contextual headers, metadata |
| Ingestion | hardcoded lists or one file | `ingestion.py` | Whole folder, PDFs with page numbers, incremental updates |
| Hybrid retrieval | `rag_04` (concatenate results) | `retrieval.py` | Reciprocal Rank Fusion, proper tokenisation |
| Reranking | `rag_05` | `retrieval.py` | Relevance threshold, so irrelevant questions are declined |
| Query transformation | `rag_06` | not included yet | See exercise 3 below |
| Generation | `rag_02` | `prompts/`, `llm.py`, `pipeline.py` | Versioned prompts, citations, retries, timeouts, token counts |
| Evaluation | `rag_07` (ad hoc) | `evaluation.py` + `eval/golden.jsonl` | Fixed dataset, saved reports, CI quality gate |
| Interface | `input()` loop | `api.py`, `cli.py` | HTTP API, validation, error codes, health checks |
| Operations | none | Docker, compose, CI, logging | Reproducible, observable, tested deployments |

---

## 6. Exercises to go further

Each exercise follows the production workflow: **measure → change → measure again**.
Run `rag eval` before and after, and compare the two reports in `eval/reports/`.

1. **Tune chunking.** `RAG_CHUNK_SIZE=150 rag ingest --rebuild && rag eval`. Does hit rate
   or answer accuracy change? Try 40 too. Restore with `rag ingest --rebuild`.
2. **Write prompt v2.** Copy `prompts/answer_v1.txt` to `answer_v2.txt`, change the
   instructions, then run `RAG_PROMPT_VERSION=v2 rag eval`. Compare it with v1.
3. **Add query transformation.** Port multi-query or HyDE from `rag_06` into
   `retrieval.py` behind a setting, and measure whether `candidate_recall` improves.
4. **Grow the golden set.** Add 5 harder questions to `eval/golden.jsonl`, including
   ones that combine two sections. Which ones fail, and is the cause retrieval or generation?
5. **Add a document.** Drop a new `.md` file into `data/`, run `rag ingest`, and ask about it.
6. **Swap the model.** `ollama pull qwen2.5:3b`, then `RAG_LLM_MODEL=qwen2.5:3b rag eval`.
   Compare accuracy and latency with llama3.2.
7. **Tune the threshold.** Lower `RAG_MIN_RERANK_SCORE` to `-10`, then raise it to `0`. Watch
   `refusal_accuracy` and `false_refusals` move in opposite directions.

---

## 7. Glossary

| Term | Meaning |
|---|---|
| **Embedding** | A list of numbers representing the meaning of a text; similar meanings give nearby vectors |
| **Cosine similarity** | How closely two vectors point in the same direction: 1 = same meaning, 0 = unrelated |
| **Vector database** | Stores embeddings and finds the nearest ones to a query quickly (ChromaDB here) |
| **Chunk** | A small passage of a document, the unit that is retrieved |
| **Dense retrieval** | Search by meaning, using embeddings |
| **Sparse retrieval / BM25** | Search by keywords, weighting rare words more |
| **Hybrid retrieval** | Dense + sparse together |
| **RRF (Reciprocal Rank Fusion)** | Merges ranked lists by summing `1 / (60 + rank)`; no score normalisation needed |
| **Cross-encoder / reranker** | A model that reads question and chunk together and scores relevance precisely |
| **Top-k / top-n** | How many results to keep at a stage |
| **Grounding** | Making the LLM answer only from the provided context |
| **Hallucination** | A confident answer not supported by any source |
| **Faithfulness** | Whether every claim in an answer is supported by the retrieved context |
| **Hit rate** | Share of questions where a correct chunk was retrieved |
| **MRR (Mean Reciprocal Rank)** | Average of 1/rank of the first correct chunk: 1.0 means it was always ranked first |
| **Golden dataset** | A fixed set of questions with known answers, used to measure quality |
| **LLM-as-judge** | Using an LLM to grade answers; useful but unreliable with small models |
| **Prompt injection** | Text inside documents trying to give the model instructions |
| **Ollama** | Runs open-source LLMs locally (here llama3.2) |
| **Incremental indexing** | Re-processing only the documents that changed |
