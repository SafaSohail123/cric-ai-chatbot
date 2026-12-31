# Cric AI — Cricket RAG Chatbot

A standalone **Cricket RAG AI Chatbot** built with **Playwright (headless Chrome/Edge) Browser Scraping**, **ChromaDB Vector Database**, **FastAPI**, **Groq API**, and a modern emerald-and-gold Web Chat UI.

## Architecture

```text
Playwright Headless Chrome Scraper (app/scraper.py)
        ↓  (clean text, tables, headings)
Overlapping Chunker (app/database.py)
        ↓
ChromaDB Persistent Vector DB (data/chroma_db/) + Manifest (data/scraped_pages.json)
        ↓
Semantic Retrieval + Groq API LLM (app/rag.py)
        ↓
FastAPI Backend (app/main.py) + Responsive Chat UI (static/)
```

## 1. Run the Server

From `c:\Users\HP\CareBridge\cric-ai-chatbot`:

```powershell
.\venv\Scripts\uvicorn.exe app.main:app --reload --host 127.0.0.1 --port 8001
```

Open **http://127.0.0.1:8001** in your browser.

## 2. Connect Your Groq API Key

1. Get a free API key from [https://console.groq.com/keys](https://console.groq.com/keys) (starts with `gsk_...`).
2. Either:
   - Paste it directly into the **Groq API Setup** panel in the left sidebar and click **Test & Connect Groq**, **OR**
   - Put it in `cric-ai-chatbot/.env`:

```env
GROQ_API_KEY=gsk_your_real_key_here
GROQ_MODEL=llama-3.3-70b-versatile
```

> Before connecting a Groq key, Cric AI runs in **Retrieval Preview** mode — searching ChromaDB and showing matching cricket excerpts with clickable citations. Once you save your key, AI answers activate automatically on the next message.

## 3. Scrape Cricket Pages & Rebuild Database

### Seed Cricket Knowledge Base (10 curated pages)
```powershell
.\venv\Scripts\python.exe scripts\build_knowledge_base.py --seed --replace
```

### Scrape Extra Cricket URLs
```powershell
.\venv\Scripts\python.exe scripts\build_knowledge_base.py --urls "https://en.wikipedia.org/wiki/Wasim_Akram" "https://en.wikipedia.org/wiki/MS_Dhoni"
```

### Crawl a Website from CLI or Web UI
```powershell
.\venv\Scripts\python.exe scripts\build_knowledge_base.py --url "https://en.wikipedia.org/wiki/Test_cricket" --max-pages 5 --path-prefix "/wiki/"
```

You can also use the **Browser Scraper** form and 1-click preset chips directly in the Web UI sidebar.

## 4. Deploy to Vercel / Render (Free 24/7 Cloud Hosting)

This repository includes slim deploy dependencies (`requirements.txt`), `main.py`, `vercel.json`, and `render.yaml`. On serverless/cloud hosts where ChromaDB/Playwright are omitted, `KnowledgeBaseDB` automatically uses a built-in pure-Python **BM25** retriever over the bundled `data/scraped_pages.json` knowledge base and falls back to `httpx` scraping.

### Vercel Free
1. Open [https://vercel.com/new](https://vercel.com/new) and import this GitHub repository.
2. Add Environment Variables:
   - `GROQ_API_KEY` = your `gsk_...` key from [console.groq.com/keys](https://console.groq.com/keys)
   - `GROQ_MODEL` = `llama-3.3-70b-versatile` (optional)
3. Click **Deploy**.

### Render Free
1. Open [https://dashboard.render.com/blueprints](https://dashboard.render.com/blueprints) and connect this repository (uses `render.yaml`).
2. Set `GROQ_API_KEY` when prompted and deploy.

## 5. Run Tests

```powershell
.\venv\Scripts\python.exe -m pytest tests -v
```
