from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import os
import re
from collections import deque
from datetime import datetime, timezone
from typing import Iterable
from urllib.parse import urldefrag, urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

SKIP_EXTENSIONS = {
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".svg",
    ".ico",
    ".zip",
    ".tar",
    ".gz",
    ".css",
    ".js",
    ".mjs",
    ".xml",
    ".json",
    ".woff",
    ".woff2",
    ".ttf",
    ".mp4",
    ".mp3",
    ".mov",
    ".avi",
}

NOISY_TAGS = [
    "script",
    "style",
    "noscript",
    "svg",
    "iframe",
    "header",
    "footer",
    "nav",
    "aside",
    "form",
    "button",
]

WIKI_NOISE_SELECTORS = [
    ".mw-editsection",
    ".reference",
    ".reflist",
    ".navbox",
    ".vertical-navbox",
    ".sidebar",
    ".sistersitebox",
    ".mbox-small",
    ".ambox",
    ".hatnote",
    "sup.reference",
    ".catlinks",
    ".toc",
    "#toc",
    ".mw-jump-link",
    ".printfooter",
    ".noprint",
]

WIKI_SKIP_PREFIXES = (
    "Special:",
    "File:",
    "Category:",
    "Help:",
    "Portal:",
    "Talk:",
    "Template:",
    "Wikipedia:",
)

BROWSER_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
]

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)


def find_system_browser() -> str | None:
    """Return path to locally installed Chrome or Edge executable if found."""
    for candidate in BROWSER_CANDIDATES:
        if os.path.isfile(candidate):
            return candidate
    return None


def normalize_url(url: str) -> str:
    """Strip fragments and trailing slashes (except root path) for consistent deduplication."""
    clean, _ = urldefrag(url.strip())
    parsed = urlparse(clean)
    path = parsed.path or "/"
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")
    query = f"?{parsed.query}" if parsed.query else ""
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}{path}{query}"


def _is_wiki_special_path(url: str) -> bool:
    parsed = urlparse(url)
    if "wikipedia.org" not in parsed.netloc.lower():
        return False
    if not parsed.path.startswith("/wiki/"):
        return False
    article = parsed.path[len("/wiki/") :]
    return any(article.startswith(prefix) for prefix in WIKI_SKIP_PREFIXES)


def _is_valid_crawl_url(url: str, base_netloc: str, same_domain_only: bool, path_prefix: str | None) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False
    if same_domain_only and parsed.netloc.lower() != base_netloc.lower():
        return False
    lower_path = parsed.path.lower()
    if any(lower_path.endswith(ext) for ext in SKIP_EXTENSIONS):
        return False
    if _is_wiki_special_path(url):
        return False
    if path_prefix:
        prefix = path_prefix.strip()
        if prefix and not prefix.startswith("/"):
            prefix = "/" + prefix
        if prefix and not parsed.path.startswith(prefix):
            return False
    return True


def _clean_whitespace(text: str) -> str:
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _truncate_at_boundary(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    cutoff = text.rfind("\n\n", 0, max_chars)
    if cutoff >= int(max_chars * 0.6):
        return text[:cutoff].strip()
    cutoff = text.rfind(". ", 0, max_chars)
    if cutoff >= int(max_chars * 0.6):
        return text[: cutoff + 1].strip()
    return text[:max_chars].strip()


def extract_page_data(
    html: str,
    url: str,
    scrape_method: str = "playwright-chrome",
    max_chars: int = 30000,
) -> tuple[dict | None, list[str]]:
    """Parse HTML into structured clean text plus normalized outgoing HTTP(S) links."""
    soup = BeautifulSoup(html, "html.parser")
    norm_url = normalize_url(url)

    title = ""
    if soup.title and soup.title.string:
        title = _clean_whitespace(soup.title.string)
    if not title:
        h1 = soup.find("h1")
        if h1:
            title = _clean_whitespace(h1.get_text(" ", strip=True))
    if not title:
        title = norm_url

    meta_desc = ""
    meta_tag = soup.find("meta", attrs={"name": "description"})
    if meta_tag and meta_tag.get("content"):
        meta_desc = _clean_whitespace(str(meta_tag["content"]))

    # Collect outgoing links BEFORE stripping nav/aside elements
    link_root = (
        soup.select_one("#mw-content-text .mw-parser-output")
        or soup.find("main")
        or soup.find("article")
        or soup.body
        or soup
    )
    links: list[str] = []
    seen_links: set[str] = set()
    for a in link_root.find_all("a", href=True):
        href = str(a["href"]).strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        joined = normalize_url(urljoin(norm_url, href))
        parsed = urlparse(joined)
        if parsed.scheme in ("http", "https") and not _is_wiki_special_path(joined) and joined not in seen_links:
            seen_links.add(joined)
            links.append(joined)

    # Remove Wikipedia chrome/reference noise
    for selector in WIKI_NOISE_SELECTORS:
        for node in soup.select(selector):
            node.decompose()

    # Remove generic noisy / non-content tags
    for tag_name in NOISY_TAGS:
        for tag in soup.find_all(tag_name):
            tag.decompose()

    # Prefer Wikipedia parser output, then main/article content if substantial
    content_root = soup.select_one("#mw-content-text .mw-parser-output")
    if content_root is None or len(content_root.get_text(" ", strip=True)) <= 200:
        content_root = None
        for candidate_tag in ("main", "article"):
            node = soup.find(candidate_tag)
            if node and len(node.get_text(" ", strip=True)) > 200:
                content_root = node
                break
    if content_root is None:
        content_root = soup.body or soup

    blocks: list[str] = []
    seen_blocks: set[str] = set()

    for elem in content_root.find_all(["h1", "h2", "h3", "h4", "p", "li", "tr"]):
        # Skip nested paragraphs/list items if already represented inside a table row
        if elem.name != "tr" and elem.find_parent("tr") is not None:
            continue
        if elem.name == "tr":
            cells = [_clean_whitespace(c.get_text(" ", strip=True)) for c in elem.find_all(["th", "td"])]
            text = " | ".join(c for c in cells if c)
        else:
            text = _clean_whitespace(elem.get_text(" ", strip=True))

        if not text or len(text) < 3:
            continue
        if elem.name in ("h1", "h2", "h3", "h4"):
            prefix = "#" * int(elem.name[1])
            formatted = f"{prefix} {text}"
        elif elem.name == "li":
            formatted = f"- {text}"
        else:
            formatted = text

        if formatted in seen_blocks:
            continue
        seen_blocks.add(formatted)
        blocks.append(formatted)

    clean_text = _clean_whitespace("\n\n".join(blocks))
    if len(clean_text) < 150:
        fallback_text = _clean_whitespace(content_root.get_text("\n", strip=True))
        if len(fallback_text) > len(clean_text):
            clean_text = fallback_text

    if len(clean_text) < 150:
        return None, links

    clean_text = _truncate_at_boundary(clean_text, max_chars)

    page = {
        "url": norm_url,
        "title": title,
        "description": meta_desc,
        "text": clean_text,
        "word_count": len(clean_text.split()),
        "scrape_method": scrape_method,
        "scraped_at": datetime.now(timezone.utc).isoformat(),
    }
    return page, links


def _fetch_with_httpx(client: httpx.Client, url: str) -> tuple[str | None, str]:
    try:
        resp = client.get(url)
        if resp.status_code >= 400:
            logger.warning("httpx skipped %s (status %s)", url, resp.status_code)
            return None, "httpx-fallback"
        content_type = resp.headers.get("content-type", "").lower()
        if content_type and "html" not in content_type and "text" not in content_type:
            logger.warning("httpx skipped non-HTML %s (%s)", url, content_type)
            return None, "httpx-fallback"
        return resp.text, "httpx-fallback"
    except Exception as exc:
        logger.warning("httpx failed for %s: %s", url, exc)
        return None, "httpx-fallback"


def _enqueue_links(
    links: Iterable[str],
    queue: deque[str],
    visited: set[str],
    queued: set[str],
    base_netloc: str,
    same_domain_only: bool,
    path_prefix: str | None,
) -> None:
    for link in links:
        norm = normalize_url(link)
        if norm in visited or norm in queued:
            continue
        if _is_valid_crawl_url(norm, base_netloc, same_domain_only, path_prefix):
            queued.add(norm)
            queue.append(norm)


def _open_playwright_session():
    browser_path = find_system_browser()
    try:
        from playwright.sync_api import sync_playwright

        playwright_ctx = sync_playwright().start()
        launch_kwargs: dict = {
            "headless": True,
            "args": ["--disable-gpu", "--no-sandbox", "--disable-dev-shm-usage"],
        }
        if browser_path:
            launch_kwargs["executable_path"] = browser_path
        browser = playwright_ctx.chromium.launch(**launch_kwargs)
        pw_context = browser.new_context(
            user_agent=DEFAULT_USER_AGENT,
            viewport={"width": 1280, "height": 800},
            ignore_https_errors=True,
        )
        pw_page = pw_context.new_page()

        def _route_filter(route):
            if route.request.resource_type in ("image", "media", "font", "stylesheet"):
                route.abort()
            else:
                route.continue_()

        pw_page.route("**/*", _route_filter)
        logger.info("Playwright browser launched using %s", browser_path or "bundled chromium")
        return playwright_ctx, browser, pw_context, pw_page, browser_path, True
    except Exception as exc:
        logger.warning("Playwright unavailable (%s); falling back to httpx.", exc)
        return None, None, None, None, browser_path, False


def _close_playwright_session(playwright_ctx, browser, pw_context) -> None:
    if pw_context is not None:
        try:
            pw_context.close()
        except Exception:
            pass
    if browser is not None:
        try:
            browser.close()
        except Exception:
            pass
    if playwright_ctx is not None:
        try:
            playwright_ctx.stop()
        except Exception:
            pass


def _fetch_single_url(
    url: str,
    use_playwright: bool,
    pw_page,
    browser_path: str | None,
    httpx_client: httpx.Client,
    timeout_ms: int,
) -> tuple[str | None, str, str]:
    html: str | None = None
    method = "playwright-chrome"
    final_url = url

    if use_playwright and pw_page is not None:
        try:
            response = pw_page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            status = response.status if response else 200
            if status >= 400:
                logger.warning("Playwright got status %s for %s; trying httpx", status, url)
                html, method = _fetch_with_httpx(httpx_client, url)
            else:
                pw_page.wait_for_timeout(900)
                html = pw_page.content()
                candidate_url = normalize_url(pw_page.url)
                if candidate_url:
                    final_url = candidate_url
                method = "playwright-chrome" if browser_path else "playwright-chromium"
        except Exception as exc:
            logger.warning("Playwright failed on %s (%s); trying httpx", url, exc)
            html, method = _fetch_with_httpx(httpx_client, url)
    else:
        html, method = _fetch_with_httpx(httpx_client, url)

    return html, method, final_url


def scrape_urls(
    urls: list[str],
    timeout_ms: int = 25000,
    max_chars_per_page: int = 30000,
) -> list[dict]:
    """Scrape an explicit list of URLs using a shared Playwright browser session with httpx fallback."""
    cleaned_urls: list[str] = []
    seen: set[str] = set()
    for raw in urls:
        item = raw.strip()
        if not item:
            continue
        if not item.startswith(("http://", "https://")):
            raise ValueError(f"URL must start with http:// or https://: {item}")
        norm = normalize_url(item)
        if norm not in seen:
            seen.add(norm)
            cleaned_urls.append(norm)

    if not cleaned_urls:
        return []

    scraped_pages: list[dict] = []
    playwright_ctx, browser, pw_context, pw_page, browser_path, use_playwright = _open_playwright_session()
    httpx_client = httpx.Client(
        follow_redirects=True,
        timeout=20.0,
        headers={"User-Agent": DEFAULT_USER_AGENT},
    )

    try:
        for idx, current_url in enumerate(cleaned_urls, start=1):
            html, method, final_url = _fetch_single_url(
                url=current_url,
                use_playwright=use_playwright,
                pw_page=pw_page,
                browser_path=browser_path,
                httpx_client=httpx_client,
                timeout_ms=timeout_ms,
            )
            if not html:
                logger.warning("Skipped [%d/%d] %s (no HTML)", idx, len(cleaned_urls), current_url)
                continue

            page_data, _ = extract_page_data(
                html,
                final_url,
                scrape_method=method,
                max_chars=max_chars_per_page,
            )
            if page_data is not None:
                scraped_pages.append(page_data)
                logger.info(
                    "Scraped [%d/%d] %s (%d words via %s)",
                    idx,
                    len(cleaned_urls),
                    page_data["title"],
                    page_data["word_count"],
                    method,
                )
            else:
                logger.warning("Skipped [%d/%d] %s (insufficient content)", idx, len(cleaned_urls), current_url)
    finally:
        httpx_client.close()
        _close_playwright_session(playwright_ctx, browser, pw_context)

    return scraped_pages


def scrape_website(
    start_url: str,
    max_pages: int = 8,
    same_domain_only: bool = True,
    path_prefix: str | None = None,
    timeout_ms: int = 25000,
    max_chars_per_page: int = 30000,
) -> list[dict]:
    """Crawl a website starting at start_url using Playwright Chrome/Edge with httpx fallback."""
    raw_url = start_url.strip()
    if not raw_url.startswith(("http://", "https://")):
        raise ValueError("URL must start with http:// or https://")

    start = normalize_url(raw_url)
    base_netloc = urlparse(start).netloc
    max_pages = max(1, min(int(max_pages), 25))

    queue: deque[str] = deque([start])
    queued: set[str] = {start}
    visited: set[str] = set()
    scraped_pages: list[dict] = []

    playwright_ctx, browser, pw_context, pw_page, browser_path, use_playwright = _open_playwright_session()
    httpx_client = httpx.Client(
        follow_redirects=True,
        timeout=20.0,
        headers={"User-Agent": DEFAULT_USER_AGENT},
    )

    try:
        while queue and len(scraped_pages) < max_pages:
            current_url = queue.popleft()
            if current_url in visited:
                continue
            visited.add(current_url)

            html, method, final_url = _fetch_single_url(
                url=current_url,
                use_playwright=use_playwright,
                pw_page=pw_page,
                browser_path=browser_path,
                httpx_client=httpx_client,
                timeout_ms=timeout_ms,
            )
            if final_url != current_url:
                visited.add(final_url)
                current_url = final_url

            if not html:
                continue

            page_data, links = extract_page_data(
                html,
                current_url,
                scrape_method=method,
                max_chars=max_chars_per_page,
            )
            _enqueue_links(
                links=links,
                queue=queue,
                visited=visited,
                queued=queued,
                base_netloc=base_netloc,
                same_domain_only=same_domain_only,
                path_prefix=path_prefix,
            )

            if page_data is not None:
                scraped_pages.append(page_data)
                logger.info(
                    "Scraped [%d/%d] %s (%d words via %s)",
                    len(scraped_pages),
                    max_pages,
                    page_data["title"],
                    page_data["word_count"],
                    method,
                )
    finally:
        httpx_client.close()
        _close_playwright_session(playwright_ctx, browser, pw_context)

    return scraped_pages


async def scrape_website_async(
    start_url: str,
    max_pages: int = 8,
    same_domain_only: bool = True,
    path_prefix: str | None = None,
    timeout_ms: int = 25000,
    max_chars_per_page: int = 30000,
) -> list[dict]:
    """Run sync Playwright scraper in a dedicated worker thread to avoid Windows event-loop conflicts."""
    loop = asyncio.get_running_loop()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return await loop.run_in_executor(
            pool,
            lambda: scrape_website(
                start_url=start_url,
                max_pages=max_pages,
                same_domain_only=same_domain_only,
                path_prefix=path_prefix,
                timeout_ms=timeout_ms,
                max_chars_per_page=max_chars_per_page,
            ),
        )
