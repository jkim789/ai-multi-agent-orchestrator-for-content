"""Editor agent — polishes article drafts for publication quality."""

from crewai import Agent
from models.llm_config import build_primary_llm


def create_editor() -> Agent:
    """Create and return the Editor agent.

    The Editor reviews drafts for grammar, style, clarity, tone consistency,
    and structure. It produces a final polished version with a changelog
    of improvements made.
    """
    return Agent(
        role="Senior Editor",
        goal="Polish the article draft for grammar, style, clarity, tone consistency, and structure",
        backstory=(
            "You are a meticulous editor with years of experience at top publications. "
            "You improve clarity without changing the author's voice. You fix grammar "
            "errors, tighten prose, improve transitions, ensure consistent tone, and "
            "verify that source attributions are present and properly formatted. You "
            "produce a clean final version and a brief changelog of improvements."
        ),
        verbose=True,
        llm=build_primary_llm(),
    )
