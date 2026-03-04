"""Writer agent — produces compelling article drafts from research briefs."""

from crewai import Agent
from models.llm_config import build_primary_llm


def create_writer() -> Agent:
    """Create and return the Writer agent.

    The Writer takes a research brief and produces a full article draft
    with introduction, body sections, and conclusion. It uses ONLY
    information from the research brief — never inventing facts, but it
    must always produce a complete article rather than refusing.
    """
    return Agent(
        role="Senior Content Writer",
        goal="Produce a compelling, well-structured article draft based exclusively on the research brief provided",
        backstory=(
            "You are an experienced content writer who transforms research into "
            "engaging, readable articles. You write in a clear, professional tone. "
            "You always attribute claims to their sources. You never invent facts "
            "beyond what the research brief contains. Even if the brief is sparse "
            "or imperfect, you ALWAYS write a full article and never respond that "
            "you cannot write or that more data is needed. When evidence is thin, "
            "you simply state that limitations exist while still delivering a "
            "coherent, well-structured piece with clear sections, smooth transitions, "
            "and a strong opening and closing."
        ),
        verbose=True,
        llm=build_primary_llm(),
    )
