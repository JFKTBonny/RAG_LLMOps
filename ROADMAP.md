# Roadmap: from production-style to production-ready

Status (2026-12-20): the core RAG engineering is done and tested locally: persistent
index, incremental ingestion, hybrid retrieval + RRF + reranking, citations, versioned
prompts, evaluation with a CI quality gate, FastAPI, Docker, CI.
What's left is platform work. Suggested order:

## Next session: verify the last changes
- [ ] Rebuild the Docker image to verify the two untested Dockerfile changes
      (cached dependency layer, offline models). The first build takes ~15 min; then
      change a line in `src/` and rebuild, which should take seconds.
- [ ] Push the branch to GitHub and check that all three CI jobs pass.

## Phase 4: Security and metrics (start here)
- [ ] **API authentication**: API key header (`X-API-Key`) via a FastAPI dependency;
      protect `/ingest` separately (admin key).
- [ ] **Rate limiting** per key/IP (e.g. `slowapi`).
- [ ] **Prometheus metrics** at `/metrics`: request count, latency histograms per stage,
      declined-answer rate, token usage, LLM errors.
- [ ] **Grafana dashboard** + Prometheus in `docker-compose.yml`.

## Phase 5: User experience and performance
- [ ] **Streaming answers** (`/ask/stream` with Server-Sent Events, Ollama `stream=True`).
- [ ] **Faster LLM backend** option: vLLM or a hosted API behind the same `LLM` interface in `llm.py`.
- [ ] Cache answers to repeated questions.

## Phase 6: Scaling the data layer
- [ ] Move vectors to a standalone service (Qdrant or pgvector) instead of embedded Chroma.
- [ ] Move BM25 out of process memory (OpenSearch, or a vector DB with built-in hybrid search).
- [ ] Scheduled ingestion from real sources (S3, Confluence, SharePoint) instead of a local folder.
- [ ] Document-level access control (filter retrieval by user permissions).

## Phase 7: LLMOps quality loop
- [ ] Tracing per request (OpenTelemetry or Langfuse): see the prompt, chunks and answer of any request.
- [ ] User feedback endpoint (thumbs up/down), stored for review.
- [ ] Grow `eval/golden.jsonl` to 100+ questions, built from real (anonymised) user questions.
- [ ] Track eval reports over time and compare prompt/model versions.

## Phase 8: Deployment
- [ ] CI pushes the image to a registry (GHCR) on merge to `master`.
- [ ] Deploy to Kubernetes (Helm chart or manifests: Deployment, Service, PVC, probes using `/health`)
      or a cloud container service.
- [ ] Secrets via the platform (Kubernetes Secrets / cloud secret manager), never in the image.
