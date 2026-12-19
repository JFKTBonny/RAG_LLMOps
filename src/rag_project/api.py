"""HTTP API.

Run with ``rag serve`` (or ``uvicorn rag_project.api:app``). Interactive docs at /docs.
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from .config import get_settings
from .llm import LLMUnavailableError
from .logging_utils import setup_logging
from .pipeline import RAGPipeline

log = logging.getLogger(__name__)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, examples=["How many vacation days do I get?"])
    faithfulness: bool | None = Field(None, description="Run the LLM judge (slower). Defaults to server setting.")


class Source(BaseModel):
    id: str
    citation: str
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    answered: bool
    sources: list[Source]
    model: str
    prompt_version: str
    timings_ms: dict[str, float]
    usage: dict[str, int]
    faithfulness: float | None = None


class IngestRequest(BaseModel):
    rebuild: bool = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    setup_logging(settings.log_level, settings.log_json)
    if getattr(app.state, "pipeline", None) is None:  # tests inject their own
        app.state.pipeline = RAGPipeline(settings)
        if app.state.pipeline.store.count() == 0:
            log.warning("Index is empty: call POST /ingest or run `rag ingest`")
        await run_in_threadpool(app.state.pipeline.warmup)
        log.info("Models loaded, ready to serve")
    yield


app = FastAPI(title="TechCorp RAG API", version="0.2.0", lifespan=lifespan)


def get_pipeline(request: Request) -> RAGPipeline:
    return request.app.state.pipeline


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["x-request-id"] = request_id
    log.info("request", extra={"request_id": request_id, "method": request.method, "path": request.url.path,
                               "status": response.status_code,
                               "duration_ms": round((time.perf_counter() - start) * 1000, 1)})
    return response


@app.get("/health")
def health(pipeline: RAGPipeline = Depends(get_pipeline)) -> dict:
    """Liveness + readiness: is the LLM reachable and is the index populated?"""
    return pipeline.health()


@app.post("/ask", response_model=AskResponse)
async def ask(body: AskRequest, pipeline: RAGPipeline = Depends(get_pipeline)) -> AskResponse:
    try:
        # The pipeline is blocking (model inference); keep the event loop free.
        answer = await run_in_threadpool(pipeline.ask, body.question, body.faithfulness)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except LLMUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    data = answer.to_dict()
    return AskResponse(**{k: v for k, v in data.items() if k in AskResponse.model_fields})


@app.post("/ingest")
async def ingest(body: IngestRequest | None = None, pipeline: RAGPipeline = Depends(get_pipeline)) -> dict:
    report = await run_in_threadpool(pipeline.ingest, bool(body and body.rebuild))
    return report.__dict__
