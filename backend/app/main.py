"""FastAPI application: HTTP layer only. Business logic lives in rag.py / skills.py / store.py."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import guardrails, rag
from .config import Settings
from .config import settings as default_settings
from .embeddings import Embedder, build_embedder
from .ingest import UnsupportedFileError, chunk_document, extract_text, guess_title, normalize_whitespace
from .llm import GenerationResult, Generator, build_user_message, friendly_api_error
from .observability import Timer, log_event, metrics, new_request_id, request_id_var, setup_logging
from .store import Document, VectorStore, new_doc_id

log = logging.getLogger("career")


# ---------- request / response models ----------------------------------------------------------
class TextDocumentIn(BaseModel):
    kind: str = Field(pattern="^(resume|job)$")
    text: str = Field(min_length=20, max_length=50_000)
    title: str | None = Field(default=None, max_length=120)


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatIn(BaseModel):
    question: str
    history: list[ChatMessage] = Field(default_factory=list)


class FeedbackIn(BaseModel):
    message_id: str
    rating: int = Field(ge=-1, le=1)
    comment: str | None = Field(default=None, max_length=1000)


def _doc_view(store: VectorStore, d: Document) -> dict:
    return {
        "id": d.id,
        "kind": d.kind,
        "label": d.label,
        "title": d.title,
        "filename": d.filename,
        "chars": len(d.text),
        "chunks": sum(1 for c in store.chunks if c.doc_id == d.id),
    }


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


# ---------- app factory --------------------------------------------------------------------------
def create_app(settings: Settings = default_settings, embedder: Embedder | None = None) -> FastAPI:
    setup_logging()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        emb = embedder or build_embedder(settings.embedding_backend, settings.embedding_model)
        app.state.store = VectorStore(embedder=emb)
        app.state.generator = Generator(settings)
        log_event(log, "startup", embedder=emb.name, llm_mode=app.state.generator.mode, model=settings.llm_model)
        if settings.load_samples_on_start:
            _load_samples(app.state.store)
        yield

    app = FastAPI(title="Career Intelligence Assistant", version="1.0.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("x-request-id") or new_request_id()
        token = request_id_var.set(rid)
        with Timer() as t:
            response = await call_next(request)
        response.headers["x-request-id"] = rid
        if request.url.path.startswith("/api"):
            metrics.inc(f"http_{response.status_code}")
            log_event(log, "http", method=request.method, path=request.url.path, status=response.status_code, ms=round(t.seconds * 1000, 1))
        request_id_var.reset(token)
        return response

    def store_of(request: Request) -> VectorStore:
        return request.app.state.store

    def _ingest(store: VectorStore, kind: str, filename: str, text: str, title: str | None) -> Document:
        text = normalize_whitespace(text)
        if len(text) < 20:
            raise HTTPException(422, "The document looks empty. If it's a scanned PDF, paste the text instead.")
        if guardrails.looks_like_injection(text):
            metrics.inc("documents_flagged_injection")
            log_event(log, "document_flagged", filename=filename, reason="possible prompt injection")
        doc = Document(id=new_doc_id(), title=title or guess_title(text, filename), kind=kind, filename=filename, text=text)
        chunks = chunk_document(doc.id, doc.title, kind, text, settings.chunk_max_chars)
        with Timer() as t:
            store.add(doc, chunks)
        metrics.observe("ingest_seconds", t.seconds)
        metrics.inc("documents_ingested")
        log_event(log, "document_ingested", kind=kind, chunks=len(chunks), chars=len(text), ms=round(t.seconds * 1000, 1))
        return doc

    def _load_samples(store: VectorStore) -> None:
        base = Path(settings.sample_data_dir)
        resume = base / "resume.md"
        if resume.exists():
            _ingest(store, "resume", resume.name, resume.read_text(), None)
        for p in sorted((base / "jobs").glob("*.md")):
            _ingest(store, "job", p.name, p.read_text(), None)

    # ---- routes ----------------------------------------------------------------------------
    @app.get("/api/health")
    def health(request: Request) -> dict:
        store = store_of(request)
        return {
            "status": "ok",
            "llm_mode": request.app.state.generator.mode,
            "model": settings.llm_model if settings.llm_enabled else None,
            "embedder": store.embedder.name,
            "documents": len(store.documents),
        }

    @app.get("/api/documents")
    def list_documents(request: Request) -> list[dict]:
        store = store_of(request)
        return [_doc_view(store, d) for d in store.documents.values()]

    @app.post("/api/documents/upload")
    async def upload_document(request: Request, file: UploadFile = File(...), kind: str = Form(...)) -> dict:
        if kind not in {"resume", "job"}:
            raise HTTPException(422, "kind must be 'resume' or 'job'")
        data = await file.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            raise HTTPException(413, f"File too large (max {settings.max_upload_bytes // (1024 * 1024)} MB)")
        try:
            text = extract_text(file.filename or "upload.txt", data)
        except UnsupportedFileError as exc:
            raise HTTPException(415, str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - corrupt PDFs raise many different errors
            raise HTTPException(422, "Couldn't read that file. Try a different PDF or paste the text.") from exc
        store = store_of(request)
        doc = _ingest(store, kind, file.filename or "upload", text, None)
        return _doc_view(store, doc)

    @app.post("/api/documents/text")
    def add_text_document(request: Request, body: TextDocumentIn) -> dict:
        store = store_of(request)
        doc = _ingest(store, body.kind, "pasted text", body.text, body.title)
        return _doc_view(store, doc)

    @app.delete("/api/documents/{doc_id}")
    def delete_document(request: Request, doc_id: str) -> dict:
        if not store_of(request).remove(doc_id):
            raise HTTPException(404, "Document not found")
        return {"deleted": doc_id}

    @app.delete("/api/documents")
    def clear_documents(request: Request) -> dict:
        store_of(request).clear()
        return {"cleared": True}

    @app.post("/api/samples")
    def load_samples(request: Request) -> list[dict]:
        store = store_of(request)
        store.clear()
        _load_samples(store)
        return [_doc_view(store, d) for d in store.documents.values()]

    @app.get("/api/fit")
    def get_fit(request: Request) -> list[dict]:
        return [r.__dict__ for r in rag.fit_reports(store_of(request))]

    @app.post("/api/chat")
    def chat(request: Request, body: ChatIn) -> StreamingResponse:
        store = store_of(request)
        generator: Generator = request.app.state.generator
        check = guardrails.check_question(body.question, settings.max_question_chars)
        if not check.ok:
            metrics.inc("guardrail_blocked")
            log_event(log, "guardrail_blocked", reason=check.reason, suspicious=check.suspicious)
            raise HTTPException(422, check.reason)
        if not store.documents:
            raise HTTPException(409, "Upload a resume and at least one job posting first (or load the samples).")

        rid = request_id_var.get()
        with Timer() as t_retrieve:
            ctx = rag.retrieve(store, body.question, settings)
        metrics.observe("retrieval_seconds", t_retrieve.seconds)

        history = rag.trim_history([m.model_dump() for m in body.history])
        user_message = build_user_message(body.question, ctx.documents_block, ctx.fit_block)
        sources = [
            {
                "label": sc.label,
                "title": sc.chunk.doc_title,
                "section": sc.chunk.section,
                "text": sc.chunk.text,
                "score": round(sc.score, 4),
            }
            for sc in ctx.chunks
        ]

        def event_stream() -> Iterator[str]:
            result = GenerationResult()
            yield _sse(
                "meta", {"message_id": rid, "sources": sources, "routed_jobs": [j.label for j in ctx.target_jobs], "mode": generator.mode}
            )
            with Timer() as t_gen:
                try:
                    for delta in generator.stream(user_message, history, result, rag.offline_answer(ctx)):
                        yield _sse("delta", {"text": delta})
                except Exception as exc:  # noqa: BLE001 - surface a friendly message, log the detail
                    metrics.inc("llm_errors")
                    log.exception("generation_failed")
                    yield _sse("error", {"message": friendly_api_error(exc)})
                    return
            metrics.observe("generation_seconds", t_gen.seconds)
            metrics.inc("chat_requests")
            metrics.inc("llm_input_tokens", result.input_tokens)
            metrics.inc("llm_output_tokens", result.output_tokens)
            cited = guardrails.cited_labels(result.text)
            grounded = bool(cited) or generator.mode == "offline"
            if not grounded:
                metrics.inc("answers_without_citation")
            log_event(
                log,
                "chat_answered",
                request_id=rid,
                question=guardrails.redact_pii(body.question)[:200],
                routed_jobs=[j.label for j in ctx.target_jobs],
                chunks=[f"{s['label']}:{s['section']}:{s['score']}" for s in sources],
                model=result.model,
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
                stop_reason=result.stop_reason,
                cited=sorted(cited),
                retrieval_ms=round(t_retrieve.seconds * 1000, 1),
                generation_ms=round(t_gen.seconds * 1000, 1),
            )
            yield _sse(
                "done",
                {
                    "grounded": grounded,
                    "cited": sorted(cited),
                    "model": result.model,
                    "latency_ms": round((t_retrieve.seconds + t_gen.seconds) * 1000),
                },
            )

        return StreamingResponse(
            event_stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        )

    @app.post("/api/feedback")
    def feedback(body: FeedbackIn) -> dict:
        metrics.inc("feedback_up" if body.rating > 0 else "feedback_down")
        log_event(log, "feedback", message_id=body.message_id, rating=body.rating, comment=guardrails.redact_pii(body.comment or ""))
        return {"ok": True}

    @app.get("/api/metrics")
    def get_metrics() -> dict:
        return metrics.snapshot()

    # ---- serve the built frontend (single-container deploy) ---------------------------------
    static_dir = Path(__file__).resolve().parent.parent / "static"
    if static_dir.exists():
        app.mount("/assets", StaticFiles(directory=static_dir / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str) -> FileResponse:
            candidate = static_dir / path
            if path and candidate.is_file() and static_dir in candidate.resolve().parents:
                return FileResponse(candidate)
            return FileResponse(static_dir / "index.html")

    return app


app = create_app()
