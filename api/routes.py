from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.api.schemas import (
    AskRequest,
    AskResponse,
    Source,
    UploadResponse,
)
from backend.services.ingestion import ingestion_service
from backend.services.rag_chain import LLMGenerationError, rag_chain
from backend.utils.logger import logger

router = APIRouter()

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw_docs"


@router.post(
    "/upload",
    response_model=list[UploadResponse],
    tags=["Documents"],
)
async def upload_documents(
    files: Annotated[list[UploadFile], File(...)],
) -> list[UploadResponse]:
    """Upload and index multiple documents.

    Each file is processed independently: a failure on one file is reported
    in its own response entry rather than aborting the whole batch, so
    earlier files in the same request are neither silently dropped from the
    response nor left ingested-but-unreported.
    """
    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    responses: list[UploadResponse] = []

    for file in files:
        file_path: Path | None = None

        try:
            if not file.filename:
                raise ValueError("Filename is required.")

            extension = Path(file.filename).suffix.lower()

            if extension not in {".pdf", ".docx", ".txt"}:
                raise ValueError(
                    f"Unsupported file type: {extension}. "
                    "Supported types: .pdf, .docx, .txt"
                )

            file_path = DATA_DIR / Path(file.filename).name

            contents = await file.read()
            file_path.write_bytes(contents)

            result = ingestion_service.ingest(file_path)

            responses.append(
                UploadResponse(
                    filename=result.filename,
                    chunks_created=result.chunks_created,
                    success=True,
                    message="Document uploaded and indexed successfully.",
                )
            )

        except (OSError, ValueError) as exc:
            if file_path is not None and file_path.exists():
                file_path.unlink()

            responses.append(
                UploadResponse(
                    filename=file.filename or "unknown",
                    chunks_created=0,
                    success=False,
                    message=str(exc),
                )
            )

        except Exception:  # noqa: BLE001 - isolate one file's failure from the rest of the batch
            if file_path is not None and file_path.exists():
                file_path.unlink()

            logger.exception(
                "Unexpected error while ingesting file: %s",
                file.filename,
            )

            responses.append(
                UploadResponse(
                    filename=file.filename or "unknown",
                    chunks_created=0,
                    success=False,
                    message="An unexpected error occurred while processing this file.",
                )
            )

        finally:
            await file.close()

    return responses


@router.post(
    "/ask",
    response_model=AskResponse,
    tags=["RAG"],
)
async def ask_question(
    request: AskRequest,
) -> AskResponse:
    """Answer a question using indexed documents."""
    try:
        response = rag_chain.ask(
            question=request.question,
        )

        sources = [
            Source(
                source_file=source.source_file,
                page_number=source.page_number,
            )
            for source in response.sources
        ]

        return AskResponse(
            answer=response.answer,
            sources=sources,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except LLMGenerationError as exc:
        raise HTTPException(
            status_code=502,
            detail=str(exc),
        ) from exc
