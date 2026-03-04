"""MCP Server exposing research tools for the Researcher agent.

This is a standalone MCP server that can be run independently:
    python mcp_servers/research_tools.py

Tools exposed:
    - web_search: Search the web for current information
    - fetch_url: Fetch and extract text content from a URL
"""

from fastmcp import FastMCP
import httpx
import os
import re

mcp = FastMCP("research-tools")
DEFAULT_MAX_SEARCH_RESULTS = max(1, int(os.getenv("WEB_SEARCH_MAX_RESULTS", "3")))
WEB_SEARCH_SNIPPET_CHARS = max(120, int(os.getenv("WEB_SEARCH_SNIPPET_CHARS", "280")))
FETCH_URL_CHAR_LIMIT = max(400, int(os.getenv("FETCH_URL_CHAR_LIMIT", "1200")))
FETCH_URL_TIMEOUT_SECONDS = float(os.getenv("FETCH_URL_TIMEOUT_SECONDS", "12"))
BLOCKED_PAGE_MARKERS = (
    "enable javascript and cookies to continue",
    "just a moment",
    "access denied",
    "captcha",
)


def _truncate(text: str, limit: int) -> str:
    """Truncate text to a fixed character budget with a clear suffix."""
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + " ...[truncated]"


@mcp.tool()
async def web_search(query: str, num_results: int = 5) -> str:
    """Search the web for current information about a topic.

    Returns titles, snippets, and URLs of top results.

    Args:
        query: The search query to look up on the web.
        num_results: Number of results to return (default 5).

    Returns:
        Formatted string of search results with titles, URLs, and snippets.
    """
    effective_num_results = min(max(1, num_results), DEFAULT_MAX_SEARCH_RESULTS)
    api_key = os.getenv("SERPER_API_KEY")

    if api_key:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                "https://google.serper.dev/search",
                headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
                json={"q": query, "num": effective_num_results},
            )
            response.raise_for_status()
            data = response.json()
            results = []
            for item in data.get("organic", [])[:effective_num_results]:
                snippet = _truncate(item.get("snippet", "No snippet"), WEB_SEARCH_SNIPPET_CHARS)
                results.append(
                    f"Title: {item['title']}\n"
                    f"URL: {item['link']}\n"
                    f"Snippet: {snippet}\n"
                )
            return "\n---\n".join(results) if results else "No results found."
    else:
        from duckduckgo_search import DDGS

        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=effective_num_results))
            formatted = []
            for r in results:
                snippet = _truncate(r.get("body", "No snippet"), WEB_SEARCH_SNIPPET_CHARS)
                formatted.append(
                    f"Title: {r['title']}\n"
                    f"URL: {r['href']}\n"
                    f"Snippet: {snippet}\n"
                )
            return "\n---\n".join(formatted) if formatted else "No results found."


@mcp.tool()
async def fetch_url(url: str) -> str:
    """Fetch and extract the main text content from a web page URL.

    Args:
        url: The URL of the web page to fetch.

    Returns:
        Extracted text content truncated to a token-friendly limit.
    """
    async with httpx.AsyncClient(
        follow_redirects=True,
        timeout=FETCH_URL_TIMEOUT_SECONDS,
    ) as client:
        response = await client.get(url)
        response.raise_for_status()

        headers = getattr(response, "headers", {}) or {}
        content_type = str(headers.get("content-type", "")).lower() if hasattr(headers, "get") else ""
        normalized_url = url.lower()
        if "application/pdf" in content_type or normalized_url.endswith(".pdf"):
            return "Skipped PDF extraction to stay within token budget. Use title/snippet and cite the URL."

        text = re.sub(r"<script[^>]*>.*?</script>", "", response.text, flags=re.DOTALL)
        text = re.sub(r"<style[^>]*>.*?</style>", "", text, flags=re.DOTALL)
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        lowered = text.lower()
        if any(marker in lowered for marker in BLOCKED_PAGE_MARKERS):
            return "Page blocked by anti-bot/cookie wall; no reliable content could be extracted."
        if not text:
            return "No readable text found at this URL."

        return _truncate(text, FETCH_URL_CHAR_LIMIT)


if __name__ == "__main__":
    mcp.run()
