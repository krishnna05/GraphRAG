"""Single-workspace API. Run one Uvicorn process per persistent job database."""
from contextlib import asynccontextmanager, contextmanager
import logging
import os
from pathlib import Path
from secrets import compare_digest
from threading import BoundedSemaphore
from time import perf_counter
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.api.backend import open_backend
from app.api.jobs import Jobs, QueueFull
from app.models import AttributedAnswer

log = logging.getLogger("uvicorn.error")
MAX_BYTES = 512 * 1024


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Document(Input):
    name: str = Field(min_length=1, max_length=160)
    text: str = Field(min_length=1, max_length=50000)

    @field_validator("name", "text")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("Empty document field")
        return value  # Preserve document offsets.


class Query(Input):
    question: str = Field(min_length=1, max_length=512)
    mode: Literal["graph", "fulltext", "vector", "hybrid"] = "vector"

    @field_validator("question")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("Empty question")
        return value.strip()


class Accepted(BaseModel):
    id: str


class Status(Accepted):
    state: Literal["queued", "running", "failed", "succeeded"]
    chunks: int | None
    error: str | None
    created_at: str
    finished_at: str | None


def create_app(backend_factory=open_backend, job_path=None):
    @asynccontextmanager
    async def lifespan(app):
        key = os.environ.get("GRAPHRAG_API_KEY", "")
        if len(key) < 32 or not key.isascii() or not key.isprintable() or " " in key:
            raise RuntimeError("Set GRAPHRAG_API_KEY to a random token of at least 32 ASCII characters.")
        app.state.key = key.encode()
        path = Path(job_path or os.getenv("GRAPHRAG_JOB_DB", ".data/jobs.sqlite3"))
        with backend_factory() as backend, Jobs(path, backend.ingest).running() as jobs:
            app.state.backend = backend
            app.state.jobs = jobs
            yield

    api = FastAPI(title="GraphRAG", version="1.0.0", lifespan=lifespan)
    slots = BoundedSemaphore(4)
    protected = [Security(HTTPBearer())]

    @contextmanager
    def query_slot():
        if not slots.acquire(blocking=False):
            raise HTTPException(429, "query_capacity_reached", headers={"Retry-After": "5"})
        try:
            yield
        finally:
            slots.release()

    @api.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse({"detail": "invalid_request"}, status_code=422)

    @api.middleware("http")
    async def boundary(request: Request, call_next):
        request_id = uuid4().hex
        start = perf_counter()
        try:
            if request.scope["path"] not in {"/health/live", "/health/ready", "/docs",
                                             "/docs/oauth2-redirect", "/openapi.json", "/redoc"}:
                auth = request.headers.get("authorization", "").encode("latin1")
                if not compare_digest(auth, b"Bearer " + api.state.key):
                    raise HTTPException(401, "unauthorized", headers={"WWW-Authenticate": "Bearer"})
                if request.method == "POST":
                    length = request.headers.get("content-length")
                    if length is None:
                        raise HTTPException(411, "content_length_required")
                    if not length.isdecimal() or int(length) > MAX_BYTES:
                        raise HTTPException(413, "request_too_large")
            response = await call_next(request)
        except HTTPException as exc:
            response = JSONResponse({"detail": exc.detail}, status_code=exc.status_code, headers=exc.headers)
        except Exception as exc:
            log.error("request=%s failure=%s", request_id, type(exc).__name__)
            response = JSONResponse({"detail": "service_unavailable"}, status_code=503)
        response.headers["X-Request-ID"] = request_id
        response.headers["Cache-Control"] = "no-store"
        route = getattr(request.scope.get("route"), "path", "unmatched")
        log.info("request=%s route=%s status=%d duration_ms=%.1f", request_id, route,
                 response.status_code, (perf_counter() - start) * 1000)
        return response

    @api.get("/health/live")
    async def live():
        return {"status": "alive"}

    @api.get("/health/ready")
    def ready():
        api.state.backend.check()
        if not api.state.jobs.ready():
            raise HTTPException(503, "worker_unavailable")
        return {"status": "ready"}

    @api.post("/v1/documents", dependencies=protected, status_code=202)
    def submit(document: Document) -> Accepted:
        if not api.state.jobs.ready():
            raise HTTPException(503, "worker_unavailable")
        try:
            return Accepted(id=api.state.jobs.submit(document.name.strip(), document.text))
        except QueueFull:
            raise HTTPException(429, "queue_full", headers={"Retry-After": "30"}) from None

    @api.get("/v1/jobs/{job_id}", dependencies=protected)
    def status(job_id: str) -> Status:
        record = api.state.jobs.status(job_id)
        if not record:
            raise HTTPException(404, "job_not_found")
        return Status(**record)

    @api.post("/v1/retrieve", dependencies=protected)
    def retrieve(query: Query):
        with query_slot():
            hits, trace = api.state.backend.retrieve(query.question, query.mode)
            return {"passages": hits[:8], "trace": trace}

    @api.post("/v1/query", dependencies=protected)
    def answer(query: Query) -> AttributedAnswer:
        with query_slot():
            return api.state.backend.answer(query.question, query.mode)

    return api


app = create_app()
