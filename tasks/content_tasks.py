"""Task definitions for the content creation pipeline."""

from crewai import Task, Agent


def create_research_task(researcher: Agent) -> Task:
    """Create the research task assigned to the Researcher agent.

    Args:
        researcher: The Researcher agent instance.

    Returns:
        A CrewAI Task for researching the given topic.
    """
    return Task(
        description=(
            "Research the topic: {topic}. "
            "Use web search to find at least 5 recent, reliable sources. "
            "Extract key findings, statistics, data points, and expert opinions. "
            "Try multiple different search queries (2-3 searches max) to get comprehensive coverage. "
            "Use fetch_url sparingly (max 2 calls) only when snippets are insufficient. "
            "Hard stop: maximum 5 total tool calls across web_search + fetch_url, then finalize immediately. "
            "Skip PDF or anti-bot pages and use another source instead. "
            "{custom_instructions}"
        ),
        expected_output=(
            "A structured research brief with the following sections:\n"
            "## Research Brief: {topic}\n\n"
            "### Key Findings\n"
            "(minimum 5 findings with supporting detail)\n\n"
            "### Statistics and Data Points\n"
            "(minimum 3 data points with sources)\n\n"
            "### Expert Opinions and Quotes\n"
            "(minimum 2 quotes with attribution)\n\n"
            "### Sources\n"
            "(all sources used, minimum 5, with titles and URLs)\n\n"
            "### Suggested Article Angle\n"
            "(1-2 sentences suggesting the most compelling angle)"
        ),
        agent=researcher,
    )


def create_writing_task(writer: Agent) -> Task:
    """Create the writing task assigned to the Writer agent.

    Args:
        writer: The Writer agent instance.

    Returns:
        A CrewAI Task for writing an article from research.
    """
    return Task(
        description=(
            "Using the research brief provided, write a compelling article about: {topic}. "
            "Research brief:\n{research_brief}\n\n"
            "Rewrite feedback (if provided):\n{rewrite_feedback}\n\n"
            "The article must be 600-900 words. "
            "Use ONLY facts and information from the research brief — do not invent new facts. "
            "However, you MUST still write a complete article even if the brief has gaps or few statistics. "
            "Do NOT respond that you cannot write the article or that information is missing. "
            "Instead, write the best possible article based on the available research, "
            "and clearly attribute any claims to the sources that are present. "
            "Include inline source references throughout. "
            "Structure with clear section headings, an engaging introduction, and a strong conclusion. "
            "{custom_instructions}"
        ),
        expected_output=(
            "A complete article draft with:\n"
            "- A compelling title\n"
            "- An introduction paragraph that hooks the reader\n"
            "- 3+ body sections with clear headings\n"
            "- Inline source citations\n"
            "- A conclusion with forward-looking statement\n"
            "- A sources list at the end with URLs\n"
            "- Total length: 600-900 words"
        ),
        agent=writer,
    )


def create_editing_task(editor: Agent) -> Task:
    """Create the editing task assigned to the Editor agent.

    Args:
        editor: The Editor agent instance.

    Returns:
        A CrewAI Task for editing and polishing the article draft.
    """
    return Task(
        description=(
            "Review and polish the article draft about: {topic}. "
            "Article draft to edit:\n{draft_text}\n\n"
            "Reviewer feedback (if any):\n{reviewer_feedback}\n\n"
            "Fix grammar errors, tighten prose, improve transitions, and ensure consistent tone. "
            "Verify all source attributions are present and properly formatted. "
            "Do NOT add new facts or remove sourced claims. "
            "Do NOT dramatically change the article structure. "
            "If the draft contains meta-text like 'I cannot write this article' or complaints "
            "about missing information, you MUST rewrite it into a normal article that makes "
            "the best possible use of the available research. "
            "Produce the final publication-ready version and a changelog of improvements."
        ),
        expected_output=(
            "Two sections:\n\n"
            "# FINAL ARTICLE\n"
            "(The complete polished article, publication-ready)\n\n"
            "---\n\n"
            "# EDITOR'S CHANGELOG\n\n"
            "## Changes Made:\n"
            "(numbered list of specific changes with rationale)\n\n"
            "## Quality Assessment:\n"
            "- Grammar: {Clean / Minor issues fixed / Major issues fixed}\n"
            "- Tone: {Consistent / Adjusted for consistency}\n"
            "- Structure: {Strong / Reorganized for flow}\n"
            "- Source Attribution: {Complete / Added missing attributions}"
        ),
        agent=editor,
    )


# PLACEHOLDER: Social Media Task
# When the Social Media Agent is implemented, add a task here:
#
# def create_social_media_task(social_media_agent: Agent) -> Task:
#     return Task(
#         description="Transform the final article into platform-specific social media posts...",
#         expected_output="Twitter thread, LinkedIn post, and Instagram caption",
#         agent=social_media_agent,
#     )
