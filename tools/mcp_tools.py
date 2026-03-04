"""CrewAI-compatible tool wrappers for MCP server research tools.

These wrappers bridge the MCP server tools (defined in mcp_servers/research_tools.py)
with CrewAI's tool system, allowing agents to use MCP-standard tools seamlessly.
"""

import asyncio
import concurrent.futures
import os
import threading
import time
from collections import defaultdict
from typing import Awaitable, Callable

from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from mcp_servers.research_tools import fetch_url, web_search
from tools.trace_context import get_trace_context

TOOL_OUTPUT_CHAR_LIMIT = max(400, int(os.getenv("TOOL_OUTPUT_CHAR_LIMIT", "1200")))
RESEARCH_TOOL_CALL_LIMIT = max(1, int(os.getenv("RESEARCH_TOOL_CALL_LIMIT", "5")))
_tool_call_counts: dict[str, int] = defaultdict(int)
_tool_call_lock = threading.Lock()


def _run_async_tool(async_fn: Callable[..., Awaitable[str]], *args) -> str:
    """Run an async tool function from synchronous CrewAI tool hooks."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(lambda: asyncio.run(async_fn(*args)))
                return future.result()
        return asyncio.run(async_fn(*args))
    except RuntimeError:
        return asyncio.run(async_fn(*args))


def _trim_tool_output(result: str) -> str:
    """Trim tool output before it is re-injected into model context."""
    if len(result) <= TOOL_OUTPUT_CHAR_LIMIT:
        return result
    return result[:TOOL_OUTPUT_CHAR_LIMIT].rstrip() + " ...[truncated]"


def init_tool_budget(task_id: str) -> None:
    """Initialize per-task research tool-call budget counter."""
    if not task_id:
        return
    with _tool_call_lock:
        _tool_call_counts[task_id] = 0


def clear_tool_budget(task_id: str) -> None:
    """Clear per-task research tool-call budget counter."""
    if not task_id:
        return
    with _tool_call_lock:
        _tool_call_counts.pop(task_id, None)


def _try_consume_tool_budget(task_id: str) -> tuple[bool, int]:
    """Consume one tool-call budget unit for this task, if available."""
    with _tool_call_lock:
        used = _tool_call_counts.get(task_id, 0)
        if used >= RESEARCH_TOOL_CALL_LIMIT:
            return False, used
        used += 1
        _tool_call_counts[task_id] = used
        return True, used


def _log_tool_call(tool_name: str, tool_input: str, runner: Callable[[], str]) -> str:
    """Execute a tool call and emit a trace entry when task context exists."""
    task_id, trace_logger = get_trace_context()
    started = time.time()

    if task_id:
        allowed, used = _try_consume_tool_budget(task_id)
        if not allowed:
            duration_ms = int((time.time() - started) * 1000)
            budget_message = (
                f"Research tool-call budget reached ({RESEARCH_TOOL_CALL_LIMIT} calls). "
                "Do not call tools again. Finalize the research brief from existing findings."
            )
            if trace_logger:
                trace_logger(
                    task_id=task_id,
                    agent_name="Researcher",
                    action="tool_call",
                    input_summary=f"{tool_name} blocked by tool budget",
                    output_summary=budget_message[:500],
                    tool_name=tool_name,
                    tool_input=tool_input,
                    tool_output=budget_message[:500],
                    duration_ms=duration_ms,
                )
            return budget_message
    else:
        used = 0

    try:
        raw_result = runner()
        result = _trim_tool_output(raw_result)
        duration_ms = int((time.time() - started) * 1000)
        if task_id and trace_logger:
            trace_logger(
                task_id=task_id,
                agent_name="Researcher",
                action="tool_call",
                input_summary=(
                    f"{tool_name} executed ({used}/{RESEARCH_TOOL_CALL_LIMIT})"
                    if used
                    else f"{tool_name} executed"
                ),
                output_summary=result[:500],
                tool_name=tool_name,
                tool_input=tool_input,
                tool_output=result[:500],
                duration_ms=duration_ms,
            )
        return result
    except Exception as exc:
        duration_ms = int((time.time() - started) * 1000)
        if task_id and trace_logger:
            trace_logger(
                task_id=task_id,
                agent_name="Researcher",
                action="error",
                input_summary=f"{tool_name} failed: {str(exc)[:300]}",
                tool_name=tool_name,
                tool_input=tool_input,
                duration_ms=duration_ms,
            )
        raise


class WebSearchInput(BaseModel):
    """Input schema for the web search tool."""
    query: str = Field(description="The search query to look up on the web")


class WebSearchTool(BaseTool):
    """Search the web for current information using the MCP research tools server."""
    name: str = "Web Search"
    description: str = "Search the web for current information about any topic. Returns titles, snippets, and URLs."
    args_schema: type[BaseModel] = WebSearchInput

    def _run(self, query: str) -> str:
        """Execute a web search query and return formatted results."""
        return _log_tool_call(
            tool_name="web_search",
            tool_input=query,
            runner=lambda: _run_async_tool(web_search, query),
        )


class FetchURLInput(BaseModel):
    """Input schema for the URL fetch tool."""
    url: str = Field(description="The URL of the web page to fetch")


class FetchURLTool(BaseTool):
    """Fetch and extract text content from a web page using the MCP research tools server."""
    name: str = "Fetch URL"
    description: str = "Fetch and extract the text content from a specific web page URL."
    args_schema: type[BaseModel] = FetchURLInput

    def _run(self, url: str) -> str:
        """Fetch a URL and return the extracted text content."""
        return _log_tool_call(
            tool_name="fetch_url",
            tool_input=url,
            runner=lambda: _run_async_tool(fetch_url, url),
        )
