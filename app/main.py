from __future__ import annotations

import logging
from typing import Callable

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import (
    PLACEHOLDER_KEYS,
    PLACEHOLDER_KEY_VALUE,
    reload_settings,
    save_groq_config,
    settings,
)
from app.database import KnowledgeBaseDB
from app.rag import CricAIRAG
from app.schemas import (
    ChatRequest,
    ChatResponse,
    GroqConfigRequest,
    GroqConfigResponse,
    HealthResponse,
    ScrapedPageSummary,
    ScrapeRequest,
    ScrapeResponse,
)
from app.scraper import scrape_website_async

AVAILABLE_GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "meta-llama/llama-4-scout-17b-16e-instruct",
]


def verify_groq_key(api_key: str) -> None:
    """Verify a Groq API key by listing available models."""
    from groq import Groq

    client = Groq(api_key=api_key, timeout=10.0)
    client.models.list()


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def create_app(
    db_override: KnowledgeBaseDB | None = None,
    rag_override: CricAIRAG | None = None,
    groq_verifier: Callable[[str], None] | None = None,
) -> FastAPI:
    app = FastAPI(
        title=settings.app_name,
        description="Cricket RAG AI Chatbot powered by Playwright Browser Scraping, ChromaDB, and Groq API.",
        version="1.0.0",
    )

    db = db_override or KnowledgeBaseDB(
        chroma_dir=settings.chroma_dir,
        scraped_json_path=settings.scraped_json_path,
        collection_name=settings.chroma_collection,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    rag = rag_override or CricAIRAG(db=db, settings=settings)

    verifier = groq_verifier or verify_groq_key

    app.state.db = db
    app.state.rag = rag

    if settings.static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(settings.static_dir)), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_index():
        index_path = settings.static_dir / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="UI static files not found.")
        return FileResponse(str(index_path))

    @app.get("/api/health", response_model=HealthResponse)
    async def health():
        active_settings = reload_settings()
        app.state.rag.settings = active_settings
        stats = app.state.db.get_stats()
        return HealthResponse(
            status="ok",
            app_name=active_settings.app_name,
            groq_configured=active_settings.is_groq_configured(),
            groq_model=active_settings.groq_model,
            masked_groq_key=active_settings.masked_groq_key(),
            available_models=AVAILABLE_GROQ_MODELS,
            total_pages=stats["total_pages"],
            total_chunks=stats["total_chunks"],
        )

    @app.post("/api/config/groq", response_model=GroqConfigResponse)
    async def configure_groq(req: GroqConfigRequest):
        api_key = req.api_key.strip() if req.api_key is not None else None
        model = req.model.strip() if req.model is not None else None

        if api_key == "":
            api_key = None
        if model == "":
            model = None

        if api_key is not None:
            if api_key.lower() in PLACEHOLDER_KEYS or api_key.lower().startswith("gsk_your_"):
                raise HTTPException(
                    status_code=400,
                    detail="Please enter a real Groq API key (starting with gsk_...).",
                )
            if req.verify:
                try:
                    verifier(api_key)
                except Exception as exc:
                    err_text = str(exc)
                    if "401" in err_text or "invalid_api_key" in err_text.lower() or "api key" in err_text.lower():
                        detail = "Invalid Groq API key. Double-check your key at console.groq.com/keys."
                    elif "429" in err_text or "rate" in err_text.lower():
                        detail = "Groq rate limit reached while verifying key. Please try again in a moment."
                    else:
                        detail = f"Could not verify Groq API key: {err_text[:160]}"
                    raise HTTPException(status_code=400, detail=detail) from exc
        elif model is None:
            raise HTTPException(status_code=400, detail="Provide a Groq API key or choose a model to update.")

        if model is not None and model not in AVAILABLE_GROQ_MODELS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported model '{model}'. Choose one of: {', '.join(AVAILABLE_GROQ_MODELS)}.",
            )

        updated = save_groq_config(api_key=api_key, model=model)
        app.state.rag.settings = updated

        if api_key is not None:
            message = f"Groq API verified and connected ({updated.groq_model})."
        elif updated.is_groq_configured():
            message = f"Model switched to {updated.groq_model}."
        else:
            message = f"Default model saved as {updated.groq_model}. Add your Groq API key to enable AI replies."

        return GroqConfigResponse(
            status="ok",
            groq_configured=updated.is_groq_configured(),
            groq_model=updated.groq_model,
            masked_groq_key=updated.masked_groq_key(),
            message=message,
        )

    @app.delete("/api/config/groq", response_model=GroqConfigResponse)
    async def disconnect_groq():
        updated = save_groq_config(api_key=PLACEHOLDER_KEY_VALUE)
        app.state.rag.settings = updated
        return GroqConfigResponse(
            status="disconnected",
            groq_configured=False,
            groq_model=updated.groq_model,
            masked_groq_key=None,
            message="Groq API key removed. Switched back to Retrieval Preview mode.",
        )

    @app.get("/api/sources")
    async def list_sources():
        return app.state.db.get_stats()

    @app.post("/api/chat", response_model=ChatResponse)
    async def chat(req: ChatRequest):
        active_settings = reload_settings()
        app.state.rag.settings = active_settings
        history_dicts = [m.model_dump() for m in req.history]
        return app.state.rag.answer(
            message=req.message,
            history=history_dicts,
            top_k=req.top_k,
        )

    @app.post("/api/scrape", response_model=ScrapeResponse)
    async def scrape(req: ScrapeRequest):
        raw_url = req.url.strip()
        if not raw_url.startswith(("http://", "https://")):
            raise HTTPException(status_code=400, detail="URL must start with http:// or https://")

        try:
            pages = await scrape_website_async(
                start_url=raw_url,
                max_pages=req.max_pages,
                same_domain_only=req.same_domain_only,
                path_prefix=req.path_prefix or None,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Scraping failed: %s", exc)
            raise HTTPException(status_code=500, detail=f"Scraping failed: {exc}") from exc

        if not pages:
            raise HTTPException(
                status_code=400,
                detail="No readable content could be extracted from that URL. Check the URL or try a broader path prefix.",
            )

        summary = app.state.db.upsert_pages(pages, replace_all=req.replace_existing)
        return ScrapeResponse(
            pages_scraped=summary["pages_processed"],
            chunks_indexed=summary["chunks_upserted"],
            total_chunks_in_db=summary["total_chunks"],
            total_pages_in_db=summary["total_pages"],
            pages=[
                ScrapedPageSummary(
                    url=p["url"],
                    title=p["title"],
                    word_count=p["word_count"],
                    scrape_method=p["scrape_method"],
                    scraped_at=p["scraped_at"],
                )
                for p in pages
            ],
        )

    @app.delete("/api/knowledge-base")
    async def clear_knowledge_base():
        app.state.db.clear()
        return {"status": "cleared", "total_pages": 0, "total_chunks": 0}

    return app


app = create_app()
