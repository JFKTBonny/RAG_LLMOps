# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/.cache/huggingface \
    RAG_DATA_DIR=/app/data \
    RAG_CHROMA_DIR=/app/.chroma \
    RAG_EVAL_DATASET=/app/eval/golden.jsonl \
    RAG_EVAL_REPORTS_DIR=/app/eval/reports \
    RAG_LOG_JSON=true

WORKDIR /app

# 1) Pinned third-party dependencies, in their own layer. This layer depends only
#    on requirements-freeze.txt, so editing code or docs never re-downloads them.
#    The freeze file already points pip at the CPU-only PyTorch index (~2 GB image
#    instead of ~7 GB with CUDA). Dev tools are filtered out of the runtime image.
#    The cache mount keeps downloaded wheels between builds even when the pins change.
COPY requirements-freeze.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    grep -vE '^(pytest|ruff|iniconfig|pluggy)==' requirements-freeze.txt > /tmp/requirements.txt \
    && pip install -r /tmp/requirements.txt

# 2) The application itself: small and fast, rebuilt on every code change.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps .

# Unprivileged user, created before anything is written under /app so files are
# owned correctly from the start (a later `chown -R` would duplicate every layer).
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/.cache /app/.chroma /app/eval/reports \
    && chown -R app /app
USER app

# Bake the embedding and reranker models into the image: the container then
# starts without network access and every replica uses identical model files.
ARG EMBEDDING_MODEL=all-MiniLM-L6-v2
ARG RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('${EMBEDDING_MODEL}'); CrossEncoder('${RERANKER_MODEL}')"
# Models are in the image now: never contact the Hugging Face hub at runtime.
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

COPY --chown=app data ./data
COPY --chown=app eval/golden.jsonl ./eval/golden.jsonl

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"

# Incremental ingest is a no-op when nothing changed, so it is safe on every start.
CMD ["sh", "-c", "rag ingest && rag serve --host 0.0.0.0 --port 8000"]
