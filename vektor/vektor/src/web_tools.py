"""Live web search (with fallback), Google News RSS, and SSRF-safe webpage extraction."""

import ipaddress
import logging
import socket
import xml.etree.ElementTree as ET
from typing import Dict, List
from urllib.parse import quote_plus, urljoin, urlparse

import httpx
from bs4 import BeautifulSoup
from ddgs import DDGS
from google import genai
from google.genai import types

from src.config import DEFAULT_CHAT_MODEL, load_api_key

logger = logging.getLogger("vektor.web")

_NEWS_TOPICS = {
    "WORLD", "NATION", "BUSINESS", "TECHNOLOGY",
    "ENTERTAINMENT", "SPORTS", "SCIENCE", "HEALTH",
}
_USER_AGENT = "VektorResearchBot/1.0 (+https://github.com/vektor-agent)"


def validate_public_url(url: str) -> str:
    """Validate that a URL uses http/https and resolves only to public IP addresses (SSRF protection)."""
    clean_url = url.strip()
    parsed = urlparse(clean_url)

    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Only http and https URLs are allowed.")
    if not parsed.hostname:
        raise ValueError("URL must include a valid hostname.")

    hostname = parsed.hostname.lower()
    if hostname == "localhost" or hostname.endswith(".local"):
        raise ValueError("Access to local hostnames is blocked for security.")

    try:
        addr_info = socket.getaddrinfo(hostname, None)
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve hostname '{hostname}': {exc}") from exc

    for item in addr_info:
        ip_str = item[4][0]
        ip_obj = ipaddress.ip_address(ip_str)
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            raise ValueError(
                f"Blocked unsafe IP address ({ip_str}) for security (SSRF protection)."
            )

    return clean_url


def _fallback_ddg_search(query: str, max_results: int = 5) -> str:
    """Fallback live web search using DuckDuckGo when Gemini grounding hits rate limits."""
    with DDGS() as ddgs:
        results = list(ddgs.text(query, max_results=max_results))
    if not results:
        return "No live web search results found."

    lines = ["Live Web Results (DuckDuckGo Fallback):"]
    for idx, item in enumerate(results, start=1):
        title = item.get("title", "No title")
        href = item.get("href", "")
        body = item.get("body", "")
        lines.append(f"[{idx}] {title}\nURL: {href}\nSnippet: {body}")
    return "\n\n".join(lines)


def web_search_with_grounding(query: str) -> str:
    """Search the live web using Gemini Google Search grounding, falling back to DuckDuckGo on rate limits."""
    clean_query = query.strip()
    if not clean_query:
        return "Error: Search query cannot be empty."

    try:
        load_api_key()
        client = genai.Client()
        config = types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())],
        )
        response = client.models.generate_content(
            model=DEFAULT_CHAT_MODEL,
            contents=clean_query,
            config=config,
        )

        answer = (response.text or "").strip() or "No summary returned."
        sources: List[str] = []
        seen_urls = set()

        if response.candidates and response.candidates[0].grounding_metadata:
            metadata = response.candidates[0].grounding_metadata
            chunks = getattr(metadata, "grounding_chunks", None) or []
            for chunk in chunks:
                web = getattr(chunk, "web", None)
                if web and getattr(web, "uri", None) and web.uri not in seen_urls:
                    seen_urls.add(web.uri)
                    title = getattr(web, "title", None) or "Web Source"
                    sources.append(f"- {title}: {web.uri}")

        if sources:
            return f"{answer}\n\nSources:\n" + "\n".join(sources[:5])
        return answer
    except Exception as exc:
        logger.warning("Gemini Search Grounding unavailable (%s); using DuckDuckGo fallback.", exc)
        try:
            return _fallback_ddg_search(clean_query)
        except Exception as ddg_exc:
            return f"Error: Both Gemini search and fallback search failed ({ddg_exc})."


def get_live_news(topic: str = "top", max_items: int = 5) -> List[Dict[str, str]]:
    """Fetch recent news headlines from Google News RSS feeds."""
    clean_topic = (topic or "top").strip()
    safe_limit = max(1, min(int(max_items), 10))
    upper_topic = clean_topic.upper()

    if not clean_topic or upper_topic == "TOP":
        rss_url = "https://news.google.com/rss?hl=en-US&gl=US&ceid=US:en"
    elif upper_topic in _NEWS_TOPICS:
        rss_url = f"https://news.google.com/rss/headlines/section/topic/{upper_topic}?hl=en-US&gl=US&ceid=US:en"
    else:
        rss_url = f"https://news.google.com/rss/search?q={quote_plus(clean_topic)}&hl=en-US&gl=US&ceid=US:en"

    with httpx.Client(timeout=10.0, headers={"User-Agent": _USER_AGENT}, follow_redirects=True) as client:
        resp = client.get(rss_url)
        resp.raise_for_status()

    root = ET.fromstring(resp.text)
    items: List[Dict[str, str]] = []
    for item in root.findall("./channel/item")[:safe_limit]:
        items.append({
            "title": (item.findtext("title") or "No title").strip(),
            "link": (item.findtext("link") or "").strip(),
            "published": (item.findtext("pubDate") or "").strip(),
        })
    return items


def extract_webpage_text(url: str, max_chars: int = 4000) -> str:
    """Safely fetch and extract readable text from a public webpage."""
    current_url = validate_public_url(url)
    safe_max = max(500, min(int(max_chars), 10000))

    with httpx.Client(timeout=10.0, headers={"User-Agent": _USER_AGENT}, follow_redirects=False) as client:
        for _ in range(4):
            resp = client.get(current_url)
            if resp.status_code in {301, 302, 303, 307, 308}:
                location = resp.headers.get("location")
                if not location:
                    break
                next_url = urljoin(current_url, location)
                current_url = validate_public_url(next_url)
                continue
            resp.raise_for_status()
            break
        else:
            raise ValueError("Too many redirects.")

    content_type = resp.headers.get("content-type", "").lower()
    if "text/html" not in content_type and "text/plain" not in content_type:
        raise ValueError(f"Unsupported content type: {content_type}")

    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header"]):
        tag.decompose()

    title = soup.title.string.strip() if soup.title and soup.title.string else "Untitled Page"
    lines = [line.strip() for line in soup.get_text(separator="\n").splitlines() if line.strip()]
    cleaned_text = "\n".join(lines)[:safe_max]

    return f"Title: {title}\nURL: {current_url}\n\n{cleaned_text}"
