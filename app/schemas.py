from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    history: list[ChatMessage] = Field(default_factory=list)
    top_k: int | None = Field(default=None, ge=1, le=12)


class SourceCitation(BaseModel):
    index: int
    title: str
    url: str
    snippet: str
    score: float


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceCitation] = Field(default_factory=list)
    mode: Literal["groq_rag", "retrieval_only"]
    model: str
    retrieved_count: int
    note: str | None = None


class ScrapeRequest(BaseModel):
    url: str = Field(..., min_length=4, max_length=2000)
    max_pages: int = Field(default=5, ge=1, le=25)
    same_domain_only: bool = True
    path_prefix: str | None = None
    replace_existing: bool = False


class ScrapedPageSummary(BaseModel):
    url: str
    title: str
    word_count: int
    scrape_method: str
    scraped_at: str


class ScrapeResponse(BaseModel):
    pages_scraped: int
    chunks_indexed: int
    total_chunks_in_db: int
    total_pages_in_db: int
    pages: list[ScrapedPageSummary] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    app_name: str
    groq_configured: bool
    groq_model: str
    masked_groq_key: str | None = None
    available_models: list[str] = Field(default_factory=list)
    total_pages: int
    total_chunks: int


class GroqConfigRequest(BaseModel):
    api_key: str | None = Field(default=None, max_length=500)
    model: str | None = Field(default=None, max_length=120)
    verify: bool = True


class GroqConfigResponse(BaseModel):
    status: str
    groq_configured: bool
    groq_model: str
    masked_groq_key: str | None = None
    message: str
