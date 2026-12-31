from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings
from app.database import KnowledgeBaseDB
from app.scraper import scrape_urls, scrape_website

DEFAULT_CRICKET_URLS = [
    "https://en.wikipedia.org/wiki/Cricket",
    "https://en.wikipedia.org/wiki/Laws_of_Cricket",
    "https://en.wikipedia.org/wiki/Cricket_World_Cup",
    "https://en.wikipedia.org/wiki/ICC_Men%27s_T20_World_Cup",
    "https://en.wikipedia.org/wiki/ICC_Champions_Trophy",
    "https://en.wikipedia.org/wiki/Pakistan_Super_League",
    "https://en.wikipedia.org/wiki/Indian_Premier_League",
    "https://en.wikipedia.org/wiki/International_Cricket_Council",
    "https://en.wikipedia.org/wiki/Babar_Azam",
    "https://en.wikipedia.org/wiki/Virat_Kohli",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Scrape cricket webpages with headless Chrome/Edge (Playwright) and build the Cric AI ChromaDB RAG database."
    )
    parser.add_argument(
        "--seed",
        action="store_true",
        help="Scrape the curated DEFAULT_CRICKET_URLS seed list (default when neither --url nor --urls is passed).",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Crawl a single starting website URL using BFS.",
    )
    parser.add_argument(
        "--urls",
        nargs="+",
        default=None,
        help="Scrape one or more explicit cricket URLs.",
    )
    parser.add_argument(
        "--path-prefix",
        default=None,
        help="Optional URL path prefix filter when crawling with --url.",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=8,
        help="Maximum pages to crawl when using --url (default: 8).",
    )
    parser.add_argument(
        "--allow-external",
        action="store_true",
        help="Allow crawling links outside the starting domain when using --url.",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Replace existing ChromaDB contents before indexing.",
    )
    args = parser.parse_args()

    if args.urls:
        print(f"\n=== Scraping {len(args.urls)} explicit cricket URLs ===")
        pages = scrape_urls(args.urls)
    elif args.url:
        print(f"\n=== Crawling: {args.url} (max_pages={args.max_pages}, prefix={args.path_prefix!r}) ===")
        pages = scrape_website(
            start_url=args.url,
            max_pages=args.max_pages,
            same_domain_only=not args.allow_external,
            path_prefix=args.path_prefix or None,
        )
    else:
        print(f"\n=== Scraping {len(DEFAULT_CRICKET_URLS)} curated Cric AI seed URLs ===")
        pages = scrape_urls(DEFAULT_CRICKET_URLS)

    if not pages:
        print("ERROR: No cricket pages were scraped.")
        return 1

    print(f"\nScraped {len(pages)} pages:")
    for i, page in enumerate(pages, start=1):
        print(f"  {i}. {page['title']} ({page['word_count']} words via {page['scrape_method']})")
        print(f"     {page['url']}")

    print(f"\n=== Indexing into ChromaDB at {settings.chroma_dir} ===")
    db = KnowledgeBaseDB(
        chroma_dir=settings.chroma_dir,
        scraped_json_path=settings.scraped_json_path,
        collection_name=settings.chroma_collection,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    summary = db.upsert_pages(pages, replace_all=args.replace)
    print(
        f"Done! Processed {summary['pages_processed']} pages, "
        f"indexed {summary['chunks_upserted']} chunks. "
        f"DB totals: {summary['total_pages']} pages, {summary['total_chunks']} chunks."
    )

    print("\n=== Sample Retrieval Checks ===")
    for sample_query in (
        "Which country has won the most Cricket World Cups?",
        "How does LBW work in cricket?",
    ):
        hits = db.search(sample_query, top_k=3)
        print(f"Query: {sample_query!r}")
        for i, hit in enumerate(hits, start=1):
            print(f"  [{i}] score={hit['score']} | {hit['title']} | {hit['url']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
