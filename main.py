from typing import Any

from fastapi import FastAPI
from fastapi.openapi.utils import get_openapi

from backend.api.routes import router
from backend.core.config import settings
from backend.utils.logger import logger

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "AI-powered RAG assistant for answering questions from internal documents."
    ),
)

app.include_router(router)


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
    """Log application startup."""
    logger.info("%s is starting...", settings.app_name)


@app.get("/health", tags=["Health"])
async def health_check() -> dict[str, str]:
    """Check whether the SmartDoc API is running."""
    return {
        "status": "healthy",
        "service": settings.app_name,
        "version": settings.app_version,
    }
