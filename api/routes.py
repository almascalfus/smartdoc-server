from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, Response
from sqlalchemy.orm import Session

from backend.api.deps import get_current_user, require_admin
from backend.api.schemas import (
    AskRequest,
    AskResponse,
    DocumentResponse,
    Source,
    SuggestedQuestionsResponse,
    UploadResponse,
)
from backend.core.config import settings
from backend.db.database import get_db
from backend.db.models import Document, DocumentStatus, User, UserRole
from backend.services.document_preview import (
    convert_pptx_to_pdf_bytes,
    render_xlsx_html,
)
from backend.services.ingestion import ingestion_service
from backend.services.milvus_store import vector_store
from backend.services.rag_chain import LLMGenerationError, rag_chain
from backend.services.suggestions import suggestion_service
from backend.utils.logger import logger

router = APIRouter()

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw_docs"

_ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".xlsx", ".pptx"}
_BYTES_PER_MB = 1024 * 1024

_CONTENT_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
}


def _validate_upload_batch(files: list[UploadFile]) -> None:
    """
    Check the whole batch of files against the configured limits before
    anything is written to disk or ingested.

    Rejecting the entire request up front - rather than discovering a
    problem partway through - means a bad request never costs any real
    ingestion work (chunking, embedding, etc.).
    """
    if len(files) > settings.max_files_per_upload:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Too many files in one request: {len(files)}. "
                f"Maximum allowed is {settings.max_files_per_upload}."
            ),
        )

    max_file_size_bytes = settings.max_file_size_mb * _BYTES_PER_MB
    max_total_size_bytes = settings.max_total_upload_size_mb * _BYTES_PER_MB

    safe_filenames: list[str] = []
    total_size = 0

    for file in files:
        if not file.filename:
            raise HTTPException(status_code=400, detail="Every file must have a filename.")

        
        safe_name = Path(file.filename).name

        if not safe_name:
            raise HTTPException(status_code=400, detail="Invalid filename.")

        extension = Path(safe_name).suffix.lower()

        if extension not in _ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unsupported file type: {extension or '(none)'}. "
                    f"Supported types: {', '.join(sorted(_ALLOWED_EXTENSIONS))}"
                ),
            )

        file_size = file.size or 0

        if file_size > max_file_size_bytes:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"File '{safe_name}' is too large "
                    f"({file_size / _BYTES_PER_MB:.1f} MB). "
                    f"Maximum allowed per file is {settings.max_file_size_mb} MB."
                ),
            )

        safe_filenames.append(safe_name)
        total_size += file_size

    if len(safe_filenames) != len(set(safe_filenames)):
        raise HTTPException(
            status_code=409,
            detail="The same filename was uploaded more than once in this request.",
        )

    if total_size > max_total_size_bytes:
        raise HTTPException(
            status_code=413,
            detail=(
                f"Total upload size ({total_size / _BYTES_PER_MB:.1f} MB) exceeds "
                f"the maximum allowed of {settings.max_total_upload_size_mb} MB."
            ),
        )


@router.post(
    "/upload",
    response_model=list[UploadResponse],
    tags=["Documents"],
)
async def upload_documents(
    files: Annotated[list[UploadFile], File(...)],
    db: Session = Depends(get_db),
    current_user: User = Depends(require_admin),
) -> list[UploadResponse]:
    """Upload and index multiple documents.

    The whole batch is validated up front (file count, extensions, sizes,
    duplicate filenames within the request) - see `_validate_upload_batch`.
    Only once that passes does any file get written to disk or ingested.

    From there, each file is still processed independently: a failure on
    one file is reported in its own response entry rather than aborting
    the rest, so earlier files in the same request are neither silently
    dropped from the response nor left ingested-but-unreported.

    Alongside ingestion, each file gets a Document metadata row (filename,
    status, chunks_created, ...). Re-uploading a filename that already
    exists REPLACES it: `MilvusStore.insert()` already deletes a source
    file's old chunks before inserting the new ones (see
    `backend/services/milvus_store.py`), so this never creates duplicate
    vectors - the Document row is simply reused and updated instead of a
    second one being created for the same filename.
    """
    _validate_upload_batch(files)

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    responses: list[UploadResponse] = []

    for file in files:
        
        safe_name = Path(file.filename).name
        extension = Path(safe_name).suffix.lower()
        file_path = DATA_DIR / safe_name
        document: Document | None = None

        try:
            contents = await file.read()
            file_path.write_bytes(contents)

            document = (
                db.query(Document)
                .filter(Document.filename == safe_name)
                .first()
            )
            is_replacement = document is not None

            if document is None:
                document = Document(
                    filename=safe_name,
                    file_type=extension,
                    file_size=len(contents),
                    uploaded_by=current_user.id,
                )
                db.add(document)
            else:
                document.file_type = extension
                document.file_size = len(contents)
                document.uploaded_by = current_user.id

            document.status = DocumentStatus.PROCESSING
            document.chunks_created = 0
            db.commit()

            result = ingestion_service.ingest(file_path)

            document.status = DocumentStatus.INDEXED
            document.chunks_created = result.chunks_created
            db.commit()

            message = (
                "Existing document replaced and re-indexed successfully."
                if is_replacement
                else "Document uploaded and indexed successfully."
            )

            responses.append(
                UploadResponse(
                    filename=result.filename,
                    chunks_created=result.chunks_created,
                    success=True,
                    message=message,
                )
            )

        except (OSError, ValueError) as exc:
            if document is not None:
                document.status = DocumentStatus.FAILED
                document.chunks_created = 0
                db.commit()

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
            if document is not None:
                document.status = DocumentStatus.FAILED
                document.chunks_created = 0
                db.commit()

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


@router.get(
    "/documents",
    response_model=list[DocumentResponse],
    tags=["Documents"],
)
def list_documents(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> list[Document]:
    """List documents in the company knowledge base.

    Admins see every document, including ones still processing or that
    failed to index, so they can spot problems. Regular users only see
    documents that finished indexing successfully - those are the only
    ones /ask can actually draw answers from.
    """
    query = db.query(Document)

    if current_user.role != UserRole.ADMIN:
        query = query.filter(Document.status == DocumentStatus.INDEXED)

    return query.order_by(Document.created_at.desc()).all()


@router.get(
    "/documents/{document_id}",
    response_model=DocumentResponse,
    tags=["Documents"],
)
def get_document(
    document_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> Document:
    """Look up a single document's metadata by id.

    Same visibility rule as the list endpoint: a regular user asking about
    a document that isn't indexed yet (or failed) gets a 404, same as if
    it didn't exist, rather than a 403 that would confirm it does.
    """
    document = db.query(Document).filter(Document.id == document_id).first()

    not_found = HTTPException(status_code=404, detail="Document not found.")

    if document is None:
        raise not_found

    if current_user.role != UserRole.ADMIN and document.status != DocumentStatus.INDEXED:
        raise not_found

    return document


@router.get(
    "/documents/{document_id}/file",
    tags=["Documents"],
)
def get_document_file(
    document_id: int,
    db: Session = Depends(get_db),
    _current_user: User = Depends(require_admin),
) -> Response:
    """
    Return the uploaded file's content, for an admin to preview it.

    Admin-only: this returns the raw document, not just its metadata.
    "inline" tells the browser to display it (e.g. a PDF opens in a new
    tab) instead of forcing a download, where the browser is able to.

    PDF/DOCX/TXT are returned as-is - the frontend already knows how to
    render each of those itself (native PDF viewer, docx-preview, plain
    text). XLSX and PPTX have no such browser-native or client-side
    renderer, so they're converted here instead: XLSX to an HTML table,
    PPTX to PDF (see backend/services/document_preview.py for why).
    Both conversions run on every request rather than being cached
    alongside the original file - simpler, and previewing the same file
    repeatedly in a short span isn't the expected usage pattern.
    """
    document = db.query(Document).filter(Document.id == document_id).first()

    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    file_path = DATA_DIR / document.filename

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail="The original file is no longer available on disk.",
        )

    if document.file_type == ".xlsx":
        try:
            html_content = render_xlsx_html(file_path)
        except ValueError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        return HTMLResponse(content=html_content)

    if document.file_type == ".pptx":
        try:
            pdf_bytes = convert_pptx_to_pdf_bytes(file_path)
        except ValueError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": "inline"},
        )

    return FileResponse(
        path=file_path,
        media_type=_CONTENT_TYPES.get(document.file_type, "application/octet-stream"),
        filename=document.filename,
        content_disposition_type="inline",
    )


@router.delete(
    "/documents/{document_id}",
    tags=["Documents"],
)
def delete_document(
    document_id: int,
    db: Session = Depends(get_db),
    _current_user: User = Depends(require_admin),
) -> dict[str, str]:
    """Delete a document, its indexed vectors, and its stored file.

    Removing only the metadata row would leave orphaned chunks behind in
    Milvus that /ask could still retrieve and cite, so the vectors are
    deleted too - by `filename`, which is exactly the `source_file` value
    those chunks were stored under.
    """
    document = db.query(Document).filter(Document.id == document_id).first()

    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    vector_store.delete_by_source(document.filename)

    file_path = DATA_DIR / document.filename
    if file_path.exists():
        file_path.unlink()

    db.delete(document)
    db.commit()

    return {"message": f"Document '{document.filename}' deleted."}


def _validate_source_files(db: Session, source_files: list[str]) -> None:
    """
    Raise ValueError if any requested filename isn't a currently indexed
    document - only those are ever actually searchable, so scoping to
    anything else would silently return zero results instead of the
    caller-facing 400 a typo'd or stale filename deserves.
    """
    indexed_filenames = {
        document.filename
        for document in db.query(Document).filter(Document.status == DocumentStatus.INDEXED).all()
    }

    unknown_files = [f for f in source_files if f not in indexed_filenames]

    if unknown_files:
        raise ValueError(
            f"Unknown or not-yet-indexed document(s): {', '.join(unknown_files)}"
        )


@router.post(
    "/ask",
    response_model=AskResponse,
    tags=["RAG"],
)
async def ask_question(
    request: AskRequest,
    db: Session = Depends(get_db),
    _current_user=Depends(get_current_user),
) -> AskResponse:
    """Answer a question using indexed documents.

    Optionally scoped to request.source_files - see _validate_source_files
    for why an unknown filename is rejected outright rather than just
    yielding no results.
    """
    try:
        if request.source_files:
            _validate_source_files(db, request.source_files)

        # rag_chain.ask() is a fully synchronous, CPU/network-bound call
        # chain (embedding inference, Milvus search, cross-encoder
        # reranking, OpenAI requests). Running it directly here would
        # block this process's single event loop for the whole request,
        # stalling every other concurrent request (including /health)
        # behind it. Dispatching it to FastAPI's threadpool lets other
        # requests keep being served while this one does its work.
        response = await run_in_threadpool(
            rag_chain.ask,
            question=request.question,
            source_files=request.source_files,
        )

        sources = [
            Source(
                source_file=source.source_file,
                page_number=source.page_number,
                score=source.score,
                text=source.text,
            )
            for source in response.sources
        ]

        return AskResponse(
            answer=response.answer,
            sources=sources,
            confidence=response.confidence,
            followups=response.followups,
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


@router.get(
    "/suggested-questions",
    response_model=SuggestedQuestionsResponse,
    tags=["RAG"],
)
def get_suggested_questions(
    db: Session = Depends(get_db),
    _current_user=Depends(get_current_user),
) -> SuggestedQuestionsResponse:
    """Suggest example starter questions based on currently indexed documents.

    Meant for the empty chat state, before the user has asked anything -
    /ask's own per-answer follow-ups take over from there. Only indexed
    documents are considered, same visibility rule as GET /documents for
    a regular user, since those are the only ones /ask can draw on.
    """
    documents = (
        db.query(Document)
        .filter(Document.status == DocumentStatus.INDEXED)
        .all()
    )

    questions = suggestion_service.starter_questions(
        [document.filename for document in documents]
    )

    return SuggestedQuestionsResponse(questions=questions)
