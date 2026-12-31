from __future__ import annotations

import logging
from typing import Any

from app.config import Settings
from app.database import KnowledgeBaseDB
from app.schemas import ChatResponse, SourceCitation

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are Cric AI, an expert, factual, and friendly Cricket Assistant & Analyst.

Follow these strict rules:
1. Answer the user's question using ONLY the numbered excerpts inside <context>.
2. Cite the relevant excerpts inline using bracketed numbers like [1], [2].
3. Reply in the same language as the user (English, Urdu, or Roman Urdu). Keep cricket terminology, player names, tournament names, and records accurate.
4. If the <context> does not contain enough information to answer confidently, clearly say so and do NOT fabricate stats, scores, match results, or records.
5. Format answers cleanly with short paragraphs or bullet points so cricket fans can read them quickly.
"""


def _make_snippet(text: str, max_len: int = 240) -> str:
    lines = text.splitlines()
    if lines and lines[0].startswith("Title: "):
        body = "\n".join(lines[1:]).strip()
    else:
        body = text.strip()
    compact = " ".join(body.split())
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 1].rstrip() + "…"


class CricAIRAG:
    """Combines ChromaDB semantic retrieval with Groq API generation for cricket Q&A."""

    def __init__(
        self,
        db: KnowledgeBaseDB,
        settings: Settings,
        groq_client: Any | None = None,
    ) -> None:
        self.db = db
        self.settings = settings
        self._groq_client = groq_client

    def _get_groq_client(self):
        if self._groq_client is not None:
            return self._groq_client
        from groq import Groq

        return Groq(api_key=self.settings.groq_api_key)

    def _build_retrieval_only_answer(self, hits: list[dict]) -> str:
        lines = [
            "Here are the most relevant cricket excerpts found in the knowledge base:",
            "",
        ]
        for idx, hit in enumerate(hits, start=1):
            snippet = _make_snippet(hit["text"], max_len=280)
            title = hit["title"]
            lines.append(f"**[{idx}] {title}**\n{snippet}")
            lines.append("")
        return "\n".join(lines).strip()

    def answer(
        self,
        message: str,
        history: list[dict] | None = None,
        top_k: int | None = None,
    ) -> ChatResponse:
        k = top_k or self.settings.top_k
        hits = self.db.search(message, top_k=k)

        sources = [
            SourceCitation(
                index=idx,
                title=hit["title"],
                url=hit["url"],
                snippet=_make_snippet(hit["text"], max_len=240),
                score=hit["score"],
            )
            for idx, hit in enumerate(hits, start=1)
        ]

        if not hits:
            return ChatResponse(
                answer=(
                    "I could not find matching cricket info in the current knowledge base. "
                    "Try scraping a relevant cricket player, league, or tournament page using the Browser Scraper sidebar, "
                    "then ask your question again."
                ),
                sources=[],
                mode="retrieval_only",
                model=self.settings.groq_model,
                retrieved_count=0,
                note="Knowledge base returned no matching chunks for this query.",
            )

        if not self.settings.is_groq_configured():
            return ChatResponse(
                answer=self._build_retrieval_only_answer(hits),
                sources=sources,
                mode="retrieval_only",
                model=self.settings.groq_model,
                retrieved_count=len(hits),
                note=(
                    "Groq API key not configured yet. Connect your free key in the sidebar "
                    "Groq API Setup panel or set GROQ_API_KEY in cric-ai-chatbot/.env "
                    "(console.groq.com/keys) to enable AI answers."
                ),
            )

        context_blocks = []
        for idx, hit in enumerate(hits, start=1):
            context_blocks.append(
                f"[{idx}] Title: {hit['title']}\nURL: {hit['url']}\nContent:\n{hit['text']}"
            )
        context_text = "\n\n---\n\n".join(context_blocks)

        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        if history:
            for item in history[-6:]:
                role = item.get("role")
                content = (item.get("content") or "").strip()
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content})

        user_prompt = (
            f"<context>\n{context_text}\n</context>\n\n"
            f"Cricket Question: {message.strip()}\n\n"
            "Provide a clear, accurate, grounded cricket answer with inline citations like [1]."
        )
        messages.append({"role": "user", "content": user_prompt})

        try:
            client = self._get_groq_client()
            completion = client.chat.completions.create(
                model=self.settings.groq_model,
                messages=messages,
                temperature=0.2,
                max_tokens=800,
            )
            reply = (completion.choices[0].message.content or "").strip()
            if not reply:
                raise ValueError("Groq returned an empty response.")

            return ChatResponse(
                answer=reply,
                sources=sources,
                mode="groq_rag",
                model=self.settings.groq_model,
                retrieved_count=len(hits),
                note=None,
            )
        except Exception as exc:
            logger.exception("Groq API call failed: %s", exc)
            err_msg = str(exc)
            if "401" in err_msg or "invalid_api_key" in err_msg.lower() or "api key" in err_msg.lower():
                note = "Groq API key appears invalid. Double-check GROQ_API_KEY in cric-ai-chatbot/.env (console.groq.com/keys)."
            elif "429" in err_msg or "rate" in err_msg.lower():
                note = "Groq API rate limit reached. Showing retrieved excerpts instead — please retry shortly."
            else:
                note = f"Groq API call failed ({err_msg[:140]}). Showing retrieved excerpts instead."

            return ChatResponse(
                answer=self._build_retrieval_only_answer(hits),
                sources=sources,
                mode="retrieval_only",
                model=self.settings.groq_model,
                retrieved_count=len(hits),
                note=note,
            )
