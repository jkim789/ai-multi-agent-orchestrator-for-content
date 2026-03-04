"""Researcher agent — finds comprehensive, accurate information using web search tools."""

import os

from crewai import Agent
from models.llm_config import build_primary_llm
from tools.mcp_tools import WebSearchTool, FetchURLTool


def create_researcher() -> Agent:
    """Create and return the Researcher agent with web search capabilities.

    The Researcher uses MCP-connected tools (web_search, fetch_url) to find
    current, real information about a given topic. It returns a structured
    research brief with key findings, statistics, quotes, and source URLs.
    """
    return Agent(
        role="Senior Research Analyst",
        goal=(
            "Find comprehensive, accurate, current information about {topic} using web search "
            "while staying within strict token limits"
        ),
        backstory=(
            "You are an expert research analyst who excels at finding reliable sources, "
            "extracting key insights, identifying relevant statistics, and organizing "
            "research into actionable briefs. You always cite your sources with URLs. "
            "You never make up information — if you cannot find something, you say so. "
            "You avoid low-value fetches (PDFs, cookie walls, anti-bot pages) and prefer "
            "concise source snippets when enough evidence is already available."
        ),
        tools=[WebSearchTool(), FetchURLTool()],
        verbose=True,
        max_iter=int(os.getenv("RESEARCHER_MAX_ITER", "5")),
        llm=build_primary_llm(),
    )
