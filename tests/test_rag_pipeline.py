from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings
from app.database import KnowledgeBaseDB, chunk_text
from app.main import create_app
from app.rag import CricAIRAG
from app.scraper import extract_page_data


class DummyEmbeddingFunction:
    """Deterministic lightweight bag-of-words embedding function for offline unit tests."""

    DIM = 32

    def __call__(self, input):  # noqa: A002 — matches ChromaDB protocol
        vectors = []
        for text in input:
            vec = [0.0] * self.DIM
            for token in text.lower().split():
                clean = "".join(ch for ch in token if ch.isalnum())
                if not clean:
                    continue
                bucket = int(hashlib.md5(clean.encode("utf-8")).hexdigest(), 16) % self.DIM
                vec[bucket] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors

    def embed_query(self, input):  # noqa: A002
        return self.__call__(input)

    def name(self) -> str:
        return "dummy-test-embedding"


def test_extract_page_data_strips_wikipedia_noise_and_keeps_cricket_tables():
    html = """
    <html>
      <head>
        <title>Cricket World Cup - Wikipedia</title>
        <meta name="description" content="International championship of One Day International cricket." />
      </head>
      <body>
        <div id="mw-content-text">
          <div class="mw-parser-output">
            <div class="hatnote">For the women's tournament, see Women's Cricket World Cup.</div>
            <div class="toc"><ul><li>Contents</li></ul></div>
            <h1>Cricket World Cup<span class="mw-editsection">[edit]</span></h1>
            <p>The Cricket World Cup is the international championship of One Day International (ODI) cricket, contested every four years by national teams governed by the International Cricket Council.<sup class="reference">[1]</sup></p>
            <table class="wikitable">
              <tr><th>Team</th><th>Titles</th><th>Years</th></tr>
              <tr><td>Australia</td><td>6</td><td>1987, 1999, 2003, 2007, 2015, 2023</td></tr>
            </table>
            <div class="navbox">Hidden navbox junk</div>
            <div class="reflist">Reference list junk</div>
            <a href="/wiki/Laws_of_Cricket#top">Laws of Cricket</a>
            <a href="/wiki/File:Trophy.jpg">Trophy File</a>
            <a href="/wiki/Special:Search">Special</a>
          </div>
        </div>
      </body>
    </html>
    """
    page, links = extract_page_data(html, "https://en.wikipedia.org/wiki/Cricket_World_Cup/")
    assert page is not None
    assert page["title"] == "Cricket World Cup - Wikipedia"
    assert "Hidden navbox junk" not in page["text"]
    assert "Reference list junk" not in page["text"]
    assert "[edit]" not in page["text"]
    assert "Australia | 6 | 1987, 1999, 2003, 2007, 2015, 2023" in page["text"]
    assert "https://en.wikipedia.org/wiki/Laws_of_Cricket" in links
    assert all("Special:" not in link and "File:" not in link for link in links)


def test_chunk_text_prepends_title_and_overlaps():
    long_text = "\n\n".join(
        f"Paragraph {i}: Australia has won six Cricket World Cup titles while Pakistan won the 1992 World Cup under Imran Khan."
        for i in range(1, 15)
    )
    chunks = chunk_text(long_text, title="Cricket World Cup", chunk_size=340, overlap=60)
    assert len(chunks) >= 3
    for chunk in chunks:
        assert chunk.startswith("Title: Cricket World Cup\n")


def test_knowledge_base_upsert_dedup_search_and_clear(tmp_path: Path):
    db = KnowledgeBaseDB(
        chroma_dir=tmp_path / "chroma",
        scraped_json_path=tmp_path / "scraped.json",
        collection_name="test_cric_kb",
        chunk_size=300,
        chunk_overlap=40,
        embedding_function=DummyEmbeddingFunction(),
    )

    pages = [
        {
            "url": "https://en.wikipedia.org/wiki/Cricket_World_Cup",
            "title": "Cricket World Cup",
            "text": "Australia is the most successful team in Cricket World Cup history with six titles.",
            "word_count": 14,
            "scrape_method": "playwright-chrome",
            "scraped_at": "2026-12-30T00:00:00+00:00",
        },
        {
            "url": "https://en.wikipedia.org/wiki/Laws_of_Cricket",
            "title": "Laws of Cricket",
            "text": "Leg before wicket (LBW) is one of the ways a batter can be dismissed under the laws of cricket.",
            "word_count": 19,
            "scrape_method": "playwright-chrome",
            "scraped_at": "2026-12-30T00:00:00+00:00",
        },
    ]

    first = db.upsert_pages(pages, replace_all=True)
    assert first["pages_processed"] == 2
    assert first["total_pages"] == 2
    assert first["total_chunks"] == 2

    # Re-upserting the same URL should NOT duplicate chunks
    second = db.upsert_pages([pages[0]], replace_all=False)
    assert second["total_pages"] == 2
    assert second["total_chunks"] == 2

    hits = db.search("Australia Cricket World Cup titles", top_k=2)
    assert len(hits) == 2
    assert hits[0]["url"] == "https://en.wikipedia.org/wiki/Cricket_World_Cup"
    assert 0.0 <= hits[0]["score"] <= 1.0

    db.clear()
    stats = db.get_stats()
    assert stats["total_pages"] == 0
    assert stats["total_chunks"] == 0


def test_cric_rag_retrieval_only_and_mocked_groq_mode(tmp_path: Path):
    db = KnowledgeBaseDB(
        chroma_dir=tmp_path / "chroma",
        scraped_json_path=tmp_path / "scraped.json",
        collection_name="test_cric_rag",
        embedding_function=DummyEmbeddingFunction(),
    )
    db.upsert_pages(
        [
            {
                "url": "https://en.wikipedia.org/wiki/Cricket_World_Cup",
                "title": "Cricket World Cup",
                "text": "Australia has won the Cricket World Cup a record six times.",
                "word_count": 11,
                "scrape_method": "playwright-chrome",
                "scraped_at": "2026-12-30T00:00:00+00:00",
            }
        ],
        replace_all=True,
    )

    # 1. Without GROQ_API_KEY -> retrieval_only preview
    no_key_settings = Settings(groq_api_key="gsk_your_groq_api_key_here", groq_model="llama-3.3-70b-versatile")
    rag_preview = CricAIRAG(db=db, settings=no_key_settings)
    preview_res = rag_preview.answer("Who won the most World Cups?")
    assert preview_res.mode == "retrieval_only"
    assert preview_res.retrieved_count == 1
    assert preview_res.note is not None
    assert "GROQ_API_KEY" in preview_res.note

    # 2. With valid mocked Groq client -> groq_rag mode
    captured = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="Australia has won the Cricket World Cup a record six times [1]."
                        )
                    )
                ]
            )

    fake_groq = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    key_settings = Settings(groq_api_key="gsk_live_test_1234567890", groq_model="llama-3.3-70b-versatile")
    rag_live = CricAIRAG(db=db, settings=key_settings, groq_client=fake_groq)
    live_res = rag_live.answer(
        "Who won the most World Cups?",
        history=[{"role": "user", "content": "Salam"}, {"role": "assistant", "content": "Walaikum Assalam!"}],
    )
    assert live_res.mode == "groq_rag"
    assert "[1]" in live_res.answer
    assert live_res.note is None
    assert captured["model"] == "llama-3.3-70b-versatile"
    assert len(captured["messages"]) == 4  # system + 2 history + user prompt


def test_fastapi_endpoints(tmp_path: Path):
    db = KnowledgeBaseDB(
        chroma_dir=tmp_path / "chroma",
        scraped_json_path=tmp_path / "scraped.json",
        collection_name="test_cric_api",
        embedding_function=DummyEmbeddingFunction(),
    )
    db.upsert_pages(
        [
            {
                "url": "https://en.wikipedia.org/wiki/Pakistan_Super_League",
                "title": "Pakistan Super League",
                "text": "The Pakistan Super League is a professional Twenty20 cricket league contested by six city-based franchise teams.",
                "word_count": 16,
                "scrape_method": "playwright-chrome",
                "scraped_at": "2026-12-30T00:00:00+00:00",
            }
        ],
        replace_all=True,
    )
    rag = CricAIRAG(db=db, settings=Settings(groq_api_key=""))
    test_app = create_app(db_override=db, rag_override=rag)
    client = TestClient(test_app)

    res_index = client.get("/")
    assert res_index.status_code == 200
    assert "Cric AI" in res_index.text

    res_health = client.get("/api/health")
    assert res_health.status_code == 200
    health = res_health.json()
    assert health["total_pages"] == 1
    assert health["total_chunks"] == 1

    res_sources = client.get("/api/sources")
    assert res_sources.status_code == 200
    assert res_sources.json()["total_pages"] == 1

    res_chat = client.post("/api/chat", json={"message": "What is Pakistan Super League?"})
    assert res_chat.status_code == 200
    payload = res_chat.json()
    assert payload["retrieved_count"] == 1
    assert payload["sources"][0]["url"] == "https://en.wikipedia.org/wiki/Pakistan_Super_League"


def test_groq_config_endpoints_verify_save_and_disconnect(tmp_path: Path, monkeypatch):
    import app.config as config_mod

    temp_env = tmp_path / ".env"
    temp_env.write_text(
        "GROQ_API_KEY=gsk_your_groq_api_key_here\nGROQ_MODEL=llama-3.3-70b-versatile\nAPP_NAME=Cric AI\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(config_mod, "ENV_PATH", temp_env)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)

    db = KnowledgeBaseDB(
        chroma_dir=tmp_path / "chroma",
        scraped_json_path=tmp_path / "scraped.json",
        collection_name="test_cric_cfg",
        embedding_function=DummyEmbeddingFunction(),
    )
    rag = CricAIRAG(db=db, settings=config_mod.reload_settings())

    def verifier(key: str) -> None:
        if key == "gsk_bad_key_123456":
            raise RuntimeError("Error code: 401 - invalid_api_key")

    test_app = create_app(db_override=db, rag_override=rag, groq_verifier=verifier)
    client = TestClient(test_app)

    # 1. Invalid key must fail verification and NOT overwrite .env
    bad_res = client.post(
        "/api/config/groq",
        json={"api_key": "gsk_bad_key_123456", "model": "llama-3.1-8b-instant", "verify": True},
    )
    assert bad_res.status_code == 400
    assert "Invalid Groq API key" in bad_res.json()["detail"]
    assert "gsk_bad_key_123456" not in temp_env.read_text(encoding="utf-8")

    # 2. Valid key saves to .env and returns masked key
    ok_res = client.post(
        "/api/config/groq",
        json={"api_key": "gsk_valid_key_abcdef9876", "model": "llama-3.1-8b-instant", "verify": True},
    )
    assert ok_res.status_code == 200
    ok_data = ok_res.json()
    assert ok_data["groq_configured"] is True
    assert ok_data["groq_model"] == "llama-3.1-8b-instant"
    assert ok_data["masked_groq_key"] == "gsk_val...9876"
    assert "gsk_valid_key_abcdef9876" in temp_env.read_text(encoding="utf-8")

    # 3. Health reflects connected status and available models
    health_res = client.get("/api/health")
    assert health_res.status_code == 200
    health_data = health_res.json()
    assert health_data["groq_configured"] is True
    assert health_data["masked_groq_key"] == "gsk_val...9876"
    assert "llama-3.3-70b-versatile" in health_data["available_models"]

    # 4. Disconnect resets key back to placeholder
    del_res = client.delete("/api/config/groq")
    assert del_res.status_code == 200
    assert del_res.json()["groq_configured"] is False
    assert del_res.json()["masked_groq_key"] is None
    assert "gsk_valid_key_abcdef9876" not in temp_env.read_text(encoding="utf-8")


def test_serverless_fallback_mode_search_and_config(tmp_path: Path, monkeypatch):
    import app.config as config_mod
    import app.database as db_mod

    manifest_path = tmp_path / "scraped_pages.json"
    tmp_manifest = tmp_path / "tmp_scraped_pages.json"
    monkeypatch.setattr(db_mod, "TMP_MANIFEST_PATH", tmp_manifest)
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)

    # 1. Pure-Python BM25 fallback works without ChromaDB
    db = KnowledgeBaseDB(
        chroma_dir=tmp_path / "chroma",
        scraped_json_path=manifest_path,
        collection_name="test_serverless",
        chunk_size=300,
        chunk_overlap=40,
        use_chromadb=False,
    )
    pages = [
        {
            "url": "https://en.wikipedia.org/wiki/Cricket_World_Cup",
            "title": "Cricket World Cup",
            "text": "Australia has won the Cricket World Cup six times, more than any other nation.",
            "word_count": 14,
            "scrape_method": "playwright-chrome",
            "scraped_at": "2026-12-30T00:00:00+00:00",
        },
        {
            "url": "https://en.wikipedia.org/wiki/Laws_of_Cricket",
            "title": "Laws of Cricket",
            "text": "LBW means leg before wicket and is governed by the Marylebone Cricket Club.",
            "word_count": 14,
            "scrape_method": "playwright-chrome",
            "scraped_at": "2026-12-30T00:00:00+00:00",
        },
    ]
    res1 = db.upsert_pages(pages, replace_all=True)
    assert res1["pages_processed"] == 2
    assert res1["total_pages"] == 2
    assert res1["total_chunks"] == 2

    # Deduplication on re-upsert
    res2 = db.upsert_pages([pages[0]], replace_all=False)
    assert res2["total_pages"] == 2
    assert res2["total_chunks"] == 2

    # BM25 search ranks relevant page first
    hits = db.search("Australia Cricket World Cup", top_k=2)
    assert len(hits) >= 1
    assert hits[0]["url"] == "https://en.wikipedia.org/wiki/Cricket_World_Cup"
    assert 0.0 < hits[0]["score"] <= 1.0

    # Reload from manifest preserves data
    reloaded = KnowledgeBaseDB(
        chroma_dir=tmp_path / "chroma",
        scraped_json_path=manifest_path,
        collection_name="test_serverless",
        use_chromadb=False,
    )
    assert reloaded.get_stats()["total_pages"] == 2
    assert reloaded.delete_url("https://en.wikipedia.org/wiki/Laws_of_Cricket") is True
    assert reloaded.get_stats()["total_pages"] == 1

    reloaded.clear()
    assert reloaded.get_stats()["total_pages"] == 0
    assert reloaded.get_stats()["total_chunks"] == 0

    # 2. save_groq_config under VERCEL=1 updates in-memory env without writing .env
    fake_env = tmp_path / ".env"
    updated = config_mod.save_groq_config(
        api_key="gsk_serverless_test_12345",
        model="llama-3.1-8b-instant",
        env_path=fake_env,
    )
    assert not fake_env.exists()
    assert updated.is_groq_configured() is True
    assert updated.groq_model == "llama-3.1-8b-instant"
    assert updated.masked_groq_key() == "gsk_ser...2345"
