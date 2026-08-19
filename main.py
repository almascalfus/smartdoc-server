import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch

# OMP_NUM_THREADS above caps OpenMP/BLAS-based backends, but PyTorch's own
# native thread pool isn't one of those on every platform (notably Apple
# Silicon, where it defaults to using every performance core for a single
# model.encode()/.predict() call regardless of that env var). Each /ask
# request runs its embedding + reranking inference on its own OS thread
# (see routes.py's run_in_threadpool), so a handful of concurrent
# requests each fanning out across every core oversubscribes the CPU -
# every thread contends for the same cores and none of them make timely
# progress, which looks indistinguishable from a hang to a waiting user.
# Capping PyTorch to one thread per call bounds total CPU usage by
# request concurrency instead of multiplying it per call.
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi

from backend.api.auth import router as auth_router
from backend.api.routes import router
from backend.core.config import settings
from backend.db.database import init_db
from backend.services.embeddings import get_embedding_model
from backend.services.reranker import get_reranker_model
from backend.utils.logger import logger

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "AI-powered RAG assistant for answering questions from internal documents."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_allowed_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
app.include_router(auth_router)


def _use_legacy_binary_format(node: Any) -> None:
    """Recursively rewrite `contentMediaType` binary schemas to `format: binary`.

    Pydantic v2 describes file upload fields (UploadFile/bytes) using the
    JSON Schema 2020-12 `contentMediaType` keyword. Swagger UI does not render
    a file picker for this on array fields (e.g. `list[UploadFile]`) - it
    falls back to plain string inputs and autofills them with randomized
    example text. The older OpenAPI 3.0 `format: binary` keyword is rendered
    correctly by Swagger UI for both single and array file fields, so we
    translate the generated schema back to it.
    """
    if isinstance(node, dict):
        if "contentMediaType" in node or "contentEncoding" in node:
            node.pop("contentMediaType", None)
            node.pop("contentEncoding", None)
            node["format"] = "binary"

        for value in node.values():
            _use_legacy_binary_format(value)

    elif isinstance(node, list):
        for item in node:
            _use_legacy_binary_format(item)


def custom_openapi() -> dict[str, Any]:
    if app.openapi_schema:
        return app.openapi_schema

    openapi_schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
    )
    _use_legacy_binary_format(openapi_schema)

    app.openapi_schema = openapi_schema
    return app.openapi_schema


app.openapi = custom_openapi


@app.on_event("startup")
async def startup_event() -> None:
    """Log application startup, ensure database tables exist, and warm
    the ML models used by /ask.

    The embedding and reranker models are loaded lazily (and cached) on
    first use - without this warmup, that ~10-15s load cost lands on
    whichever user's request happens to be the first one in after the
    process starts, making it look like a random latency spike. Loading
    them here instead means the app only reports itself ready once the
    real cost has already been paid.
    """
    logger.info("%s is starting...", settings.app_name)
    init_db()
    get_embedding_model()
    get_reranker_model()


@app.get("/health", tags=["Health"])
async def health_check() -> dict[str, str]:
    """Check whether the SmartDoc API is running."""
    return {
        "status": "healthy",
        "service": settings.app_name,
        "version": settings.app_version,
    }
