"""Tests for MCP tools and CrewAI tool wrappers."""

import pytest
from unittest.mock import patch, AsyncMock, MagicMock

from mcp_servers.research_tools import web_search, fetch_url


@pytest.mark.asyncio
async def test_web_search_duckduckgo():
    """web_search returns results when using DuckDuckGo fallback."""
    with patch.dict("os.environ", {"SERPER_API_KEY": ""}, clear=False):
        with patch("duckduckgo_search.DDGS") as mock_ddgs_cls:
            mock_ddgs = MagicMock()
            mock_ddgs.__enter__ = MagicMock(return_value=mock_ddgs)
            mock_ddgs.__exit__ = MagicMock(return_value=False)
            mock_ddgs.text.return_value = [
                {"title": "Test Result", "href": "https://example.com", "body": "Test snippet"},
                {"title": "Result 2", "href": "https://example2.com", "body": "Another snippet"},
            ]
            mock_ddgs_cls.return_value = mock_ddgs

            result = await web_search("test query")
            assert "Test Result" in result
            assert "https://example.com" in result


@pytest.mark.asyncio
async def test_web_search_serper():
    """web_search returns results when using Serper API."""
    with patch.dict("os.environ", {"SERPER_API_KEY": "test-key"}, clear=False):
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "organic": [
                {"title": "Serper Result", "link": "https://serper.dev", "snippet": "API result"},
            ]
        }

        with patch("mcp_servers.research_tools.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post.return_value = mock_response
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await web_search("test query")
            assert "Serper Result" in result
            assert "https://serper.dev" in result


@pytest.mark.asyncio
async def test_web_search_empty_results():
    """web_search handles empty results gracefully."""
    with patch.dict("os.environ", {"SERPER_API_KEY": ""}, clear=False):
        with patch("duckduckgo_search.DDGS") as mock_ddgs_cls:
            mock_ddgs = MagicMock()
            mock_ddgs.__enter__ = MagicMock(return_value=mock_ddgs)
            mock_ddgs.__exit__ = MagicMock(return_value=False)
            mock_ddgs.text.return_value = []
            mock_ddgs_cls.return_value = mock_ddgs

            result = await web_search("test query")
            assert result == "No results found."


@pytest.mark.asyncio
async def test_fetch_url_returns_text():
    """fetch_url returns extracted text from HTML page."""
    mock_response = MagicMock()
    mock_response.text = "<html><body><p>Hello World</p><script>var x = 1;</script></body></html>"

    with patch("mcp_servers.research_tools.httpx.AsyncClient") as mock_client_cls:
        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client_cls.return_value = mock_client

        result = await fetch_url("https://example.com")
        assert "Hello World" in result
        assert "var x" not in result


@pytest.mark.asyncio
async def test_fetch_url_truncates():
    """fetch_url truncates content to 5000 characters."""
    long_content = "<html><body>" + "A" * 10000 + "</body></html>"
    mock_response = MagicMock()
    mock_response.text = long_content

    with patch("mcp_servers.research_tools.httpx.AsyncClient") as mock_client_cls:
        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client_cls.return_value = mock_client

        result = await fetch_url("https://example.com")
        assert len(result) <= 5000


def test_web_search_tool_instantiation():
    """WebSearchTool can be instantiated without errors."""
    from tools.mcp_tools import WebSearchTool
    tool = WebSearchTool()
    assert tool.name == "Web Search"
    assert tool.description


def test_fetch_url_tool_instantiation():
    """FetchURLTool can be instantiated without errors."""
    from tools.mcp_tools import FetchURLTool
    tool = FetchURLTool()
    assert tool.name == "Fetch URL"
    assert tool.description


def test_research_tool_call_budget_blocks_after_limit(monkeypatch):
    """Tool wrapper enforces a hard per-task call budget."""
    import tools.mcp_tools as mcp_tools

    traces = []

    def trace_logger(**kwargs):
        traces.append(kwargs)

    task_id = "task-budget-test"
    monkeypatch.setattr(mcp_tools, "RESEARCH_TOOL_CALL_LIMIT", 2)
    monkeypatch.setattr(mcp_tools, "get_trace_context", lambda: (task_id, trace_logger))

    mcp_tools.init_tool_budget(task_id)

    first = mcp_tools._log_tool_call("web_search", "q1", lambda: "result-1")
    second = mcp_tools._log_tool_call("web_search", "q2", lambda: "result-2")
    blocked = mcp_tools._log_tool_call("web_search", "q3", lambda: "result-3")

    mcp_tools.clear_tool_budget(task_id)

    assert first == "result-1"
    assert second == "result-2"
    assert "budget reached" in blocked.lower()
    assert any("blocked by tool budget" in (t.get("input_summary") or "") for t in traces)
