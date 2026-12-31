from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

try:
    import chromadb
except ImportError:
    chromadb = None

logger = logging.getLogger(__name__)

TMP_MANIFEST_PATH = Path("/tmp/cric_ai_data/scraped_pages.json")
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "was",
    "were",
    "which",
    "who",
    "with",
}


def _tokenize(text: str) -> list[str]:
    tokens = _WORD_RE.findall((text or "").lower())
    filtered = [t for t in tokens if len(t) > 1 and t not in _STOP_WORDS]
    return filtered or tokens


def _split_long_block(block: str, max_len: int, overlap: int) -> list[str]:
    """Split a single oversized paragraph along sentence or word boundaries."""
    if len(block) <= max_len:
        return [block]

    sentences = re.split(r"(?<=[.!?])\s+", block)
    parts: list[str] = []
    current = ""

    for sentence in sentences:
        if len(sentence) > max_len:
            words = sentence.split()
            for word in words:
                if not current:
                    current = word
                elif len(current) + 1 + len(word) <= max_len:
                    current = f"{current} {word}"
                else:
                    parts.append(current)
                    tail = current[-overlap:] if overlap > 0 else ""
                    current = f"{tail} {word}".strip() if tail else word
            continue

        if not current:
            current = sentence
        elif len(current) + 1 + len(sentence) <= max_len:
            current = f"{current} {sentence}"
        else:
            parts.append(current)
            tail = current[-overlap:] if overlap > 0 else ""
            current = f"{tail} {sentence}".strip() if tail else sentence

    if current:
        parts.append(current)
    return parts


def chunk_text(
    text: str,
    title: str = "",
    chunk_size: int = 850,
    overlap: int = 140,
) -> list[str]:
    """Split page text into overlapping semantic chunks prefixed with the page title."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []

    prefix = f"Title: {title.strip()}\n" if title and title.strip() else ""
    effective_max = max(120, chunk_size - len(prefix))
    safe_overlap = max(0, min(overlap, effective_max // 2))

    raw_paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    paragraphs: list[str] = []
    for p in raw_paragraphs:
        paragraphs.extend(_split_long_block(p, effective_max, safe_overlap))

    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    for para in paragraphs:
        addition = len(para) + (2 if current_parts else 0)
        if current_parts and current_len + addition > effective_max:
            body = "\n\n".join(current_parts).strip()
            chunks.append(f"{prefix}{body}")

            if safe_overlap > 0:
                tail = body[-safe_overlap:].strip()
                space_idx = tail.find(" ")
                if 0 < space_idx < len(tail) // 2:
                    tail = tail[space_idx + 1 :].strip()
                current_parts = [tail, para] if tail else [para]
                current_len = len("\n\n".join(current_parts))
            else:
                current_parts = [para]
                current_len = len(para)
        else:
            current_parts.append(para)
            current_len += addition

    if current_parts:
        body = "\n\n".join(current_parts).strip()
        chunks.append(f"{prefix}{body}")

    return chunks


class KnowledgeBaseDB:
    """Persistent ChromaDB vector store with automatic pure-Python BM25 fallback for serverless hosts."""

    def __init__(
        self,
        chroma_dir: Path | str,
        scraped_json_path: Path | str,
        collection_name: str = "cric_ai_knowledge_base",
        chunk_size: int = 850,
        chunk_overlap: int = 140,
        embedding_function: Any | None = None,
        use_chromadb: bool | None = None,
    ) -> None:
        self.chroma_dir = Path(chroma_dir)
        self.scraped_json_path = Path(scraped_json_path)
        self.collection_name = collection_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embedding_function = embedding_function

        if use_chromadb is None:
            self.use_chromadb = chromadb is not None and os.getenv("VERCEL") != "1"
        else:
            self.use_chromadb = bool(use_chromadb and chromadb is not None)

        self.client = None
        self.collection = None
        self._mem_chunks: list[dict[str, Any]] = []
        self._doc_freqs: Counter[str] = Counter()
        self._avg_doc_len: float = 0.0

        if self.use_chromadb:
            self.chroma_dir.mkdir(parents=True, exist_ok=True)
            self.scraped_json_path.parent.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=str(self.chroma_dir))
            self.collection = self._get_or_create_collection()
        else:
            self._rebuild_memory_index(self._load_manifest())

    def _get_or_create_collection(self):
        kwargs: dict[str, Any] = {
            "name": self.collection_name,
            "metadata": {"hnsw:space": "cosine"},
        }
        if self.embedding_function is not None:
            kwargs["embedding_function"] = self.embedding_function
        return self.client.get_or_create_collection(**kwargs)

    def _read_manifest_file(self, path: Path) -> list[dict] | None:
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception as exc:
            logger.warning("Failed to read manifest %s: %s", path, exc)
            return None

    def _load_manifest(self) -> list[dict]:
        if not self.use_chromadb and os.getenv("VERCEL") == "1":
            tmp_data = self._read_manifest_file(TMP_MANIFEST_PATH)
            if tmp_data is not None:
                return tmp_data
        data = self._read_manifest_file(self.scraped_json_path)
        if data is not None:
            return data
        if not self.use_chromadb:
            tmp_data = self._read_manifest_file(TMP_MANIFEST_PATH)
            if tmp_data is not None:
                return tmp_data
        return []

    def _save_manifest(self, pages: list[dict]) -> None:
        payload = json.dumps(pages, indent=2, ensure_ascii=False)
        if not self.use_chromadb and os.getenv("VERCEL") == "1":
            TMP_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
            TMP_MANIFEST_PATH.write_text(payload, encoding="utf-8")
            return
        try:
            self.scraped_json_path.parent.mkdir(parents=True, exist_ok=True)
            self.scraped_json_path.write_text(payload, encoding="utf-8")
        except OSError:
            TMP_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
            TMP_MANIFEST_PATH.write_text(payload, encoding="utf-8")

    def _rebuild_memory_index(self, pages: list[dict]) -> None:
        chunks: list[dict[str, Any]] = []
        doc_freqs: Counter[str] = Counter()
        total_len = 0

        for page in pages:
            url = (page.get("url") or "").strip()
            text = (page.get("text") or "").strip()
            if not url or not text:
                continue
            title = (page.get("title") or url).strip()
            page_chunks = chunk_text(
                text=text,
                title=title,
                chunk_size=self.chunk_size,
                overlap=self.chunk_overlap,
            )
            for idx, chunk in enumerate(page_chunks):
                tokens = _tokenize(chunk)
                tf = Counter(tokens)
                for tok in tf:
                    doc_freqs[tok] += 1
                total_len += len(tokens)
                chunks.append(
                    {
                        "text": chunk,
                        "url": url,
                        "title": title,
                        "chunk_index": idx,
                        "tf": tf,
                        "length": len(tokens),
                    }
                )

        self._mem_chunks = chunks
        self._doc_freqs = doc_freqs
        self._avg_doc_len = (total_len / len(chunks)) if chunks else 0.0

    @staticmethod
    def _chunk_id(url: str, idx: int) -> str:
        return hashlib.sha256(f"{url}::{idx}".encode("utf-8")).hexdigest()[:24]

    def clear(self) -> None:
        if self.use_chromadb:
            try:
                self.client.delete_collection(name=self.collection_name)
            except Exception:
                pass
            self.collection = self._get_or_create_collection()
        else:
            self._rebuild_memory_index([])
        self._save_manifest([])

    def delete_url(self, url: str) -> bool:
        target = (url or "").strip()
        if not target:
            return False

        manifest = self._load_manifest()
        new_manifest = [p for p in manifest if isinstance(p, dict) and (p.get("url") or "").strip() != target]
        removed = len(new_manifest) != len(manifest)

        if self.use_chromadb:
            try:
                existing = self.collection.get(where={"url": target})
                if existing and existing.get("ids"):
                    self.collection.delete(where={"url": target})
                    removed = True
            except Exception as exc:
                logger.warning("Failed to delete URL %s from ChromaDB: %s", target, exc)
        else:
            self._rebuild_memory_index(new_manifest)

        if removed:
            self._save_manifest(new_manifest)
        return removed

    def upsert_pages(self, pages: list[dict], replace_all: bool = False) -> dict:
        if replace_all:
            self.clear()

        if not pages:
            stats = self.get_stats()
            return {
                "pages_processed": 0,
                "chunks_upserted": 0,
                "total_chunks": stats["total_chunks"],
                "total_pages": stats["total_pages"],
            }

        existing_by_url = {p["url"]: p for p in self._load_manifest() if isinstance(p, dict) and p.get("url")}

        all_ids: list[str] = []
        all_docs: list[str] = []
        all_metas: list[dict[str, Any]] = []
        pages_processed = 0
        chunks_upserted = 0

        for page in pages:
            url = (page.get("url") or "").strip()
            text = (page.get("text") or "").strip()
            if not url or not text:
                continue

            title = (page.get("title") or url).strip()
            scraped_at = page.get("scraped_at", "")
            scrape_method = page.get("scrape_method", "unknown")
            word_count = int(page.get("word_count") or len(text.split()))

            chunks = chunk_text(
                text=text,
                title=title,
                chunk_size=self.chunk_size,
                overlap=self.chunk_overlap,
            )
            if not chunks:
                continue

            if self.use_chromadb:
                try:
                    self.collection.delete(where={"url": url})
                except Exception:
                    pass

                for idx, chunk in enumerate(chunks):
                    all_ids.append(self._chunk_id(url, idx))
                    all_docs.append(chunk)
                    all_metas.append(
                        {
                            "url": url,
                            "title": title,
                            "chunk_index": idx,
                            "scraped_at": scraped_at,
                            "scrape_method": scrape_method,
                            "word_count": word_count,
                        }
                    )

            existing_by_url[url] = {
                "url": url,
                "title": title,
                "description": page.get("description", ""),
                "text": text,
                "word_count": word_count,
                "scrape_method": scrape_method,
                "scraped_at": scraped_at,
            }
            pages_processed += 1
            chunks_upserted += len(chunks)

        if self.use_chromadb and all_ids:
            batch_size = 64
            for start in range(0, len(all_ids), batch_size):
                end = start + batch_size
                self.collection.upsert(
                    ids=all_ids[start:end],
                    documents=all_docs[start:end],
                    metadatas=all_metas[start:end],
                )

        updated_pages = list(existing_by_url.values())
        self._save_manifest(updated_pages)
        if not self.use_chromadb:
            self._rebuild_memory_index(updated_pages)

        stats = self.get_stats()
        return {
            "pages_processed": pages_processed,
            "chunks_upserted": chunks_upserted,
            "total_chunks": stats["total_chunks"],
            "total_pages": stats["total_pages"],
        }

    def _search_memory_bm25(self, query: str, top_k: int) -> list[dict]:
        total_docs = len(self._mem_chunks)
        if total_docs == 0:
            return []

        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        k1 = 1.5
        b = 0.75
        avgdl = self._avg_doc_len or 1.0
        scored: list[tuple[float, dict[str, Any]]] = []

        for chunk in self._mem_chunks:
            tf = chunk["tf"]
            dl = chunk["length"] or 1
            raw_score = 0.0
            for tok in q_tokens:
                freq = tf.get(tok, 0)
                if freq <= 0:
                    continue
                df = self._doc_freqs.get(tok, 0)
                idf = math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))
                denom = freq + k1 * (1.0 - b + b * (dl / avgdl))
                raw_score += idf * (freq * (k1 + 1.0)) / denom
            if raw_score > 0.0:
                scored.append((raw_score, chunk))

        if not scored:
            return []

        scored.sort(key=lambda item: item[0], reverse=True)
        hits: list[dict] = []
        for raw_score, chunk in scored[: max(1, int(top_k))]:
            norm_score = round(min(0.99, raw_score / (raw_score + 4.0)), 4)
            hits.append(
                {
                    "text": chunk["text"],
                    "url": chunk["url"],
                    "title": chunk["title"],
                    "chunk_index": chunk["chunk_index"],
                    "score": norm_score,
                }
            )
        return hits

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if not query or not query.strip():
            return []

        if not self.use_chromadb:
            return self._search_memory_bm25(query.strip(), top_k=top_k)

        total = self.collection.count()
        if total == 0:
            return []

        n_results = max(1, min(int(top_k), total))
        results = self.collection.query(
            query_texts=[query.strip()],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        hits: list[dict] = []
        for doc, meta, dist in zip(docs, metas, distances):
            meta = meta or {}
            score = round(max(0.0, 1.0 - float(dist)), 4)
            hits.append(
                {
                    "text": doc,
                    "url": meta.get("url", ""),
                    "title": meta.get("title", "Untitled Page"),
                    "chunk_index": meta.get("chunk_index", 0),
                    "score": score,
                }
            )
        return hits

    def get_stats(self) -> dict:
        manifest = self._load_manifest()
        total_chunks = self.collection.count() if self.use_chromadb else len(self._mem_chunks)

        sources: list[dict] = []
        if manifest:
            for item in manifest:
                sources.append(
                    {
                        "url": item.get("url", ""),
                        "title": item.get("title", item.get("url", "")),
                        "word_count": int(item.get("word_count") or 0),
                        "scrape_method": item.get("scrape_method", "unknown"),
                        "scraped_at": item.get("scraped_at", ""),
                    }
                )
        elif self.use_chromadb and total_chunks > 0:
            data = self.collection.get(include=["metadatas"])
            seen: dict[str, dict] = {}
            for meta in data.get("metadatas") or []:
                if not meta:
                    continue
                url = meta.get("url", "")
                if url and url not in seen:
                    seen[url] = {
                        "url": url,
                        "title": meta.get("title", url),
                        "word_count": int(meta.get("word_count") or 0),
                        "scrape_method": meta.get("scrape_method", "unknown"),
                        "scraped_at": meta.get("scraped_at", ""),
                    }
            sources = list(seen.values())

        return {
            "total_chunks": total_chunks,
            "total_pages": len(sources),
            "sources": sources,
        }
