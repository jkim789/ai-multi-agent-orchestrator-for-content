"""CrewAI orchestration layer for the content creation pipeline.

Manages crew assembly, execution (with optional human-in-the-loop),
and trace logging for the multi-agent content creation workflow.
"""

import uuid
import time
import json
import logging
import os
import re
from datetime import datetime, timezone

from crewai import Crew, Process

from agents.researcher import create_researcher
from agents.writer import create_writer
from agents.editor import create_editor
from tasks.content_tasks import create_research_task, create_writing_task, create_editing_task
from evaluation.evaluator import evaluate_article
from database.db import get_task, update_task, insert_trace
from tools.mcp_tools import clear_tool_budget, init_tool_budget, WebSearchTool
from tools.trace_context import reset_trace_context, set_trace_context

# PLACEHOLDER: When Social Media Agent is implemented, import it here:
# from agents.social_media_agent import create_social_media_agent
# from tasks.content_tasks import create_social_media_task

logger = logging.getLogger(__name__)
INPUT_COST_PER_M = float(os.getenv("MODEL_INPUT_COST_PER_M", "0.0"))
OUTPUT_COST_PER_M = float(os.getenv("MODEL_OUTPUT_COST_PER_M", "0.0"))
GROQ_RATE_LIMIT_MAX_RETRIES = int(os.getenv("GROQ_RATE_LIMIT_MAX_RETRIES", "2"))
GROQ_RATE_LIMIT_BASE_DELAY_SECONDS = float(os.getenv("GROQ_RATE_LIMIT_BASE_DELAY_SECONDS", "12"))
GROQ_RATE_LIMIT_MAX_DELAY_SECONDS = float(os.getenv("GROQ_RATE_LIMIT_MAX_DELAY_SECONDS", "45"))
RATE_LIMIT_ERROR_PATTERNS = (
    "rate limit",
    "tokens per minute",
    "request too large for model",
    "status code: 429",
    "status code: 413",
)
RETRY_AFTER_PATTERN = re.compile(r"try again in\s*([0-9]+(?:\.[0-9]+)?)s", re.IGNORECASE)
RESEARCH_BRIEF_CHAR_LIMIT = max(600, int(os.getenv("RESEARCH_BRIEF_CHAR_LIMIT", "1800")))
ARTICLE_DRAFT_CHAR_LIMIT = max(800, int(os.getenv("ARTICLE_DRAFT_CHAR_LIMIT", "2800")))
REWRITE_FEEDBACK_CHAR_LIMIT = max(200, int(os.getenv("REWRITE_FEEDBACK_CHAR_LIMIT", "500")))


def _log_trace(
    task_id: str,
    agent_name: str,
    action: str,
    input_summary: str = "",
    output_summary: str = "",
    tool_name: str = None,
    tool_input: str = None,
    tool_output: str = None,
    duration_ms: int = None,
    tokens_input: int = 0,
    tokens_output: int = 0,
    cost_estimate_usd: float = 0.0,
) -> None:
    """Log an agent trace to the database.

    Args:
        task_id: Parent task ID.
        agent_name: Name of the agent performing the action.
        action: Type of action (start, tool_call, output, error).
        input_summary: Summary of the input (truncated to 500 chars).
        output_summary: Summary of the output (truncated to 500 chars).
        tool_name: Name of the tool used, if any.
        tool_input: Input to the tool, if any.
        tool_output: Output from the tool, if any.
        duration_ms: Duration of the action in milliseconds.
        tokens_input: Number of input tokens used.
        tokens_output: Number of output tokens used.
        cost_estimate_usd: Estimated cost in USD.
    """
    insert_trace(
        trace_id=str(uuid.uuid4()),
        task_id=task_id,
        agent_name=agent_name,
        action=action,
        timestamp=datetime.now(timezone.utc).isoformat(),
        duration_ms=duration_ms,
        input_summary=str(input_summary)[:500] if input_summary else None,
        output_summary=str(output_summary)[:500] if output_summary else None,
        tool_name=tool_name,
        tool_input=str(tool_input)[:500] if tool_input else None,
        tool_output=str(tool_output)[:500] if tool_output else None,
        tokens_input=tokens_input,
        tokens_output=tokens_output,
        cost_estimate_usd=cost_estimate_usd,
    )


def _estimate_tokens_and_cost(text: str, is_output: bool = False) -> tuple[int, float]:
    """Estimate token count and cost for a piece of text.

    Uses a rough approximation of 4 characters per token.
    Cost rates are configurable via environment variables and default to zero
    to match Groq free-tier demos.

    Args:
        text: The text to estimate tokens for.
        is_output: Whether this is output (higher cost rate).

    Returns:
        Tuple of (estimated_tokens, estimated_cost_usd).
    """
    tokens = len(text) // 4 if text else 0
    rate_per_million = OUTPUT_COST_PER_M if is_output else INPUT_COST_PER_M
    rate = rate_per_million / 1_000_000
    cost = tokens * rate
    return tokens, cost


def _is_provider_rate_limit_error(exc: Exception) -> bool:
    """Check whether an exception indicates provider-side throttling."""
    message = str(exc).lower()
    return any(pattern in message for pattern in RATE_LIMIT_ERROR_PATTERNS)


def _calculate_retry_delay(exc: Exception, attempt: int) -> float:
    """Calculate retry delay from provider hint or exponential backoff."""
    match = RETRY_AFTER_PATTERN.search(str(exc))
    if match:
        hinted_delay = float(match.group(1))
        return min(max(1.0, hinted_delay + 1.0), GROQ_RATE_LIMIT_MAX_DELAY_SECONDS)
    exponential_delay = GROQ_RATE_LIMIT_BASE_DELAY_SECONDS * (2 ** attempt)
    return min(exponential_delay, GROQ_RATE_LIMIT_MAX_DELAY_SECONDS)


def _kickoff_with_retry(task_id: str, crew: Crew, inputs: dict) -> object:
    """Run crew kickoff with retry/backoff for Groq TPM and rate-limit errors."""
    attempt = 0
    while True:
        try:
            return crew.kickoff(inputs=inputs)
        except Exception as exc:
            if not _is_provider_rate_limit_error(exc) or attempt >= GROQ_RATE_LIMIT_MAX_RETRIES:
                raise

            delay_seconds = _calculate_retry_delay(exc, attempt)
            _log_trace(
                task_id,
                "Supervisor",
                "output",
                input_summary=f"Provider rate limit reached; retrying in {delay_seconds:.1f}s",
                output_summary=str(exc)[:500],
                duration_ms=int(delay_seconds * 1000),
            )
            time.sleep(delay_seconds)
            attempt += 1


def _trim_for_prompt(text: str, limit: int) -> str:
    """Trim long context blobs before passing into the next LLM call."""
    if not text:
        return ""
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "\n...[truncated for token budget]"


def _fallback_research_brief(task_id: str, topic: str, custom_instructions: str = "") -> str:
    """Generate a minimal research brief directly via MCP tools when the LLM fails.

    This is a defensive fallback for cases where the provider returns a 200 HTTP
    status but CrewAI cannot extract a non-empty LLM response. It keeps the demo
    robust without changing the primary Groq + CrewAI architecture.

    Args:
        task_id: The parent task ID for trace logging and tool budgets.
        topic: User topic to research.
        custom_instructions: Optional user instructions to echo in the brief.

    Returns:
        A best-effort research brief string in the expected structure.
    """
    _log_trace(
        task_id,
        "Researcher",
        "output",
        input_summary="LLM returned empty response; falling back to direct MCP web_search",
    )

    web_tool = WebSearchTool()
    queries = [
        topic,
        f"{topic} statistics 2026",
        f"{topic} expert opinions 2026",
    ]
    sections: list[str] = []

    for query in queries:
        try:
            result = web_tool._run(query)
            if result and result.strip():
                sections.append(f"Query: {query}\n{result}")
        except Exception as exc:  # noqa: BLE001
            _log_trace(
                task_id,
                "Researcher",
                "error",
                input_summary=f"Fallback web_search failed: {str(exc)[:200]}",
            )

    if not sections:
        brief = (
            f"## Research Brief: {topic}\n\n"
            "### Key Findings\n"
            "No research results available due to upstream LLM/tool errors.\n\n"
            "### Statistics and Data Points\n"
            "N/A\n\n"
            "### Expert Opinions and Quotes\n"
            "N/A\n\n"
            "### Sources\n"
            "N/A\n\n"
            "### Suggested Article Angle\n"
            f"Summarize known context about {topic} as best as possible."
        )
    else:
        joined = "\n\n---\n\n".join(sections)
        brief = (
            f"## Research Brief: {topic}\n\n"
            "### Key Findings\n"
            f"{joined}\n\n"
            "### Statistics and Data Points\n"
            "Use the statistics mentioned in the snippets above; cite their URLs.\n\n"
            "### Expert Opinions and Quotes\n"
            "Use notable opinions and quotes from the snippets above; cite their URLs.\n\n"
            "### Sources\n"
            "All URLs referenced in the snippets above.\n\n"
            "### Suggested Article Angle\n"
            f"Focus on the most current and data-backed aspects of {topic} in 2026.\n\n"
            f"{custom_instructions}"
        )

    return _trim_for_prompt(brief, RESEARCH_BRIEF_CHAR_LIMIT)


def run_content_crew(task_id: str, topic: str, custom_instructions: str = "") -> None:
    """Execute the full content creation pipeline (no approval gate).

    Runs Researcher -> Writer -> Editor in explicit phases,
    then evaluates the output.

    Args:
        task_id: The task ID for tracking.
        topic: The content topic from the user.
        custom_instructions: Optional custom instructions.
    """
    start_time = time.time()
    total_tokens_in = 0
    total_tokens_out = 0
    total_cost = 0.0
    task_token = None
    logger_token = None

    try:
        task_token, logger_token = set_trace_context(task_id, _log_trace)
        init_tool_budget(task_id)
        _log_trace(task_id, "Supervisor", "start", input_summary=f"Topic: {topic}")

        # --- Phase 1/3: Research ---
        researcher = create_researcher()
        research_task = create_research_task(researcher)
        research_crew = Crew(
            agents=[researcher],
            tasks=[research_task],
            process=Process.sequential,
            verbose=True,
        )

        _log_trace(task_id, "Supervisor", "start", input_summary="Phase 1/3: Research")
        _log_trace(task_id, "Researcher", "start", input_summary=f"Researching: {topic}")
        research_start = time.time()

        try:
            research_result = _kickoff_with_retry(
                task_id,
                research_crew,
                inputs={
                    "topic": topic,
                    "custom_instructions": custom_instructions,
                },
            )
            research_output = (
                str(research_task.output) if research_task.output else str(research_result)
            )
        except Exception as exc:  # noqa: BLE001
            if "Invalid response from LLM call - None or empty" not in str(exc):
                raise
            _log_trace(
                task_id,
                "Supervisor",
                "error",
                input_summary="Researcher LLM returned empty response; using fallback research brief",
                output_summary=str(exc)[:500],
            )
            research_output = _fallback_research_brief(task_id, topic, custom_instructions)

        research_duration = int((time.time() - research_start) * 1000)
        trimmed_research_output = _trim_for_prompt(research_output, RESEARCH_BRIEF_CHAR_LIMIT)

        r_tokens_in, r_cost_in = _estimate_tokens_and_cost(topic)
        r_tokens_out, r_cost_out = _estimate_tokens_and_cost(trimmed_research_output, is_output=True)
        _log_trace(
            task_id, "Researcher", "output",
            input_summary=topic,
            output_summary=trimmed_research_output[:500],
            duration_ms=research_duration,
            tokens_input=r_tokens_in, tokens_output=r_tokens_out,
            cost_estimate_usd=r_cost_in + r_cost_out,
        )
        total_tokens_in += r_tokens_in
        total_tokens_out += r_tokens_out
        total_cost += r_cost_in + r_cost_out

        # --- Phase 2/3: Writing ---
        writer = create_writer()
        writing_task = create_writing_task(writer)
        writing_crew = Crew(
            agents=[writer],
            tasks=[writing_task],
            process=Process.sequential,
            verbose=True,
        )

        _log_trace(task_id, "Supervisor", "start", input_summary="Phase 2/3: Writing")
        _log_trace(task_id, "Writer", "start", input_summary="Received research brief")
        writing_start = time.time()

        writing_result = _kickoff_with_retry(
            task_id,
            writing_crew,
            inputs={
                "topic": topic,
                "custom_instructions": custom_instructions,
                "research_brief": trimmed_research_output,
                "rewrite_feedback": "",
            },
        )
        writing_duration = int((time.time() - writing_start) * 1000)
        writing_output = str(writing_result)
        trimmed_writing_output = _trim_for_prompt(writing_output, ARTICLE_DRAFT_CHAR_LIMIT)

        w_tokens_in, w_cost_in = _estimate_tokens_and_cost(trimmed_research_output)
        w_tokens_out, w_cost_out = _estimate_tokens_and_cost(trimmed_writing_output, is_output=True)
        _log_trace(
            task_id, "Writer", "output",
            input_summary=trimmed_research_output[:200],
            output_summary=trimmed_writing_output[:500],
            duration_ms=writing_duration,
            tokens_input=w_tokens_in, tokens_output=w_tokens_out,
            cost_estimate_usd=w_cost_in + w_cost_out,
        )
        total_tokens_in += w_tokens_in
        total_tokens_out += w_tokens_out
        total_cost += w_cost_in + w_cost_out

        # --- Phase 3/3: Editing ---
        editor = create_editor()
        editing_task = create_editing_task(editor)
        editing_crew = Crew(
            agents=[editor],
            tasks=[editing_task],
            process=Process.sequential,
            verbose=True,
        )

        _log_trace(task_id, "Supervisor", "start", input_summary="Phase 3/3: Editing")
        _log_trace(task_id, "Editor", "start", input_summary="Received article draft")
        editing_start = time.time()

        editing_result = _kickoff_with_retry(
            task_id,
            editing_crew,
            inputs={
                "topic": topic,
                "draft_text": trimmed_writing_output,
                "reviewer_feedback": "",
                "custom_instructions": "",
            },
        )
        editing_duration = int((time.time() - editing_start) * 1000)
        editing_output = str(editing_result)

        e_tokens_in, e_cost_in = _estimate_tokens_and_cost(trimmed_writing_output)
        e_tokens_out, e_cost_out = _estimate_tokens_and_cost(editing_output, is_output=True)
        _log_trace(
            task_id, "Editor", "output",
            input_summary=trimmed_writing_output[:200],
            output_summary=editing_output[:500],
            duration_ms=editing_duration,
            tokens_input=e_tokens_in, tokens_output=e_tokens_out,
            cost_estimate_usd=e_cost_in + e_cost_out,
        )
        total_tokens_in += e_tokens_in
        total_tokens_out += e_tokens_out
        total_cost += e_cost_in + e_cost_out

        # Parse final article and changelog from editor output
        final_article, editor_changelog = _parse_editor_output(editing_output)

        # Heuristic backend-level truncation detection. If the final article
        # looks like it may have been cut off by provider token limits, prepend
        # a clear warning into the editor changelog and log a trace entry so
        # API consumers (not just the UI) can see it.
        if _looks_truncated_article(final_article):
            warning = (
                "POSSIBLE TRUNCATION WARNING: The final article appears to end "
                "mid-sentence or without a clear conclusion. This may be due to "
                "LLM token limits. Consider re-running with a narrower topic or "
                "adjusted token settings (e.g., lower CREW_MAX_TOKENS or shorter drafts)."
            )
            editor_changelog = f"{warning}\n\n{editor_changelog}".strip()
            _log_trace(
                task_id,
                "Supervisor",
                "output",
                input_summary="Truncation heuristic triggered for final article",
                output_summary=warning,
            )

        # Save intermediate results
        update_task(
            task_id,
            research_brief=trimmed_research_output,
            article_draft=trimmed_writing_output,
            final_article=final_article,
            editor_changelog=editor_changelog,
        )

        # --- Evaluation ---
        _log_trace(task_id, "Supervisor", "start", input_summary="Running evaluation")
        eval_start = time.time()

        evaluation = evaluate_article(topic, trimmed_research_output, final_article)

        eval_duration = int((time.time() - eval_start) * 1000)
        _log_trace(
            task_id, "Supervisor", "output",
            input_summary="Evaluation complete",
            output_summary=json.dumps(evaluation)[:500],
            duration_ms=eval_duration,
        )

        total_duration = int((time.time() - start_time) * 1000)

        update_task(
            task_id,
            status="completed",
            completed_at=datetime.now(timezone.utc).isoformat(),
            evaluation_json=json.dumps(evaluation),
            total_tokens_used=total_tokens_in + total_tokens_out,
            total_cost_usd=total_cost,
            total_duration_ms=total_duration,
        )

        _log_trace(
            task_id, "Supervisor", "output",
            input_summary="Pipeline complete",
            output_summary=f"Task completed in {total_duration}ms",
            duration_ms=total_duration,
        )

    except Exception as e:
        logger.exception("Crew execution failed for task %s", task_id)
        duration = int((time.time() - start_time) * 1000)
        _log_trace(
            task_id, "Supervisor", "error",
            input_summary=f"Error: {str(e)[:400]}",
            duration_ms=duration,
        )
        update_task(
            task_id,
            status="failed",
            error_message=str(e)[:1000],
            completed_at=datetime.now(timezone.utc).isoformat(),
            total_duration_ms=duration,
        )
    finally:
        clear_tool_budget(task_id)
        reset_trace_context(task_token, logger_token)


def run_phase1_crew(task_id: str, topic: str, custom_instructions: str = "") -> None:
    """Execute Phase 1 of the pipeline (Research + Writing only).

    Used when human approval is required. Pauses after Writer output.

    Args:
        task_id: The task ID for tracking.
        topic: The content topic from the user.
        custom_instructions: Optional custom instructions.
    """
    start_time = time.time()
    task_token = None
    logger_token = None

    try:
        task_token, logger_token = set_trace_context(task_id, _log_trace)
        init_tool_budget(task_id)
        _log_trace(task_id, "Supervisor", "start", input_summary=f"Phase 1 — Topic: {topic}")

        researcher = create_researcher()
        research_task = create_research_task(researcher)
        research_crew = Crew(
            agents=[researcher],
            tasks=[research_task],
            process=Process.sequential,
            verbose=True,
        )

        _log_trace(task_id, "Researcher", "start", input_summary=f"Researching: {topic}")

        try:
            research_result = _kickoff_with_retry(
                task_id,
                research_crew,
                inputs={
                    "topic": topic,
                    "custom_instructions": custom_instructions,
                },
            )
            research_output = (
                str(research_task.output) if research_task.output else str(research_result)
            )
        except Exception as exc:  # noqa: BLE001
            if "Invalid response from LLM call - None or empty" not in str(exc):
                raise
            _log_trace(
                task_id,
                "Supervisor",
                "error",
                input_summary="Researcher LLM returned empty response; using fallback research brief",
                output_summary=str(exc)[:500],
            )
            research_output = _fallback_research_brief(task_id, topic, custom_instructions)

        trimmed_research_output = _trim_for_prompt(research_output, RESEARCH_BRIEF_CHAR_LIMIT)

        r_tokens_out, r_cost = _estimate_tokens_and_cost(trimmed_research_output, is_output=True)
        _log_trace(
            task_id, "Researcher", "output",
            output_summary=trimmed_research_output[:500],
            tokens_output=r_tokens_out,
            cost_estimate_usd=r_cost,
        )

        writer = create_writer()
        writing_task = create_writing_task(writer)
        writing_crew = Crew(
            agents=[writer],
            tasks=[writing_task],
            process=Process.sequential,
            verbose=True,
        )

        _log_trace(task_id, "Writer", "start", input_summary="Received research brief")

        writing_result = _kickoff_with_retry(
            task_id,
            writing_crew,
            inputs={
                "topic": topic,
                "custom_instructions": custom_instructions,
                "research_brief": trimmed_research_output,
                "rewrite_feedback": "",
            },
        )
        writing_output = str(writing_result)
        trimmed_writing_output = _trim_for_prompt(writing_output, ARTICLE_DRAFT_CHAR_LIMIT)

        w_tokens_out, w_cost = _estimate_tokens_and_cost(trimmed_writing_output, is_output=True)
        _log_trace(
            task_id, "Writer", "output",
            output_summary=trimmed_writing_output[:500],
            tokens_output=w_tokens_out,
            cost_estimate_usd=w_cost,
        )

        duration = int((time.time() - start_time) * 1000)

        update_task(
            task_id,
            status="awaiting_approval",
            research_brief=trimmed_research_output,
            article_draft=trimmed_writing_output,
            total_duration_ms=duration,
            total_tokens_used=r_tokens_out + w_tokens_out,
            total_cost_usd=r_cost + w_cost,
        )

        _log_trace(
            task_id, "Supervisor", "output",
            input_summary="Phase 1 complete — awaiting human approval",
            duration_ms=duration,
        )

    except Exception as e:
        logger.exception("Phase 1 failed for task %s", task_id)
        duration = int((time.time() - start_time) * 1000)
        _log_trace(task_id, "Supervisor", "error", input_summary=str(e)[:400], duration_ms=duration)
        update_task(
            task_id,
            status="failed",
            error_message=str(e)[:1000],
            completed_at=datetime.now(timezone.utc).isoformat(),
            total_duration_ms=duration,
        )
    finally:
        clear_tool_budget(task_id)
        reset_trace_context(task_token, logger_token)


def run_phase2_crew(task_id: str, topic: str, draft_text: str, feedback: str = "") -> None:
    """Execute Phase 2 of the pipeline (Editing + Evaluation).

    Called after human approval of the draft.

    Args:
        task_id: The task ID for tracking.
        topic: The original content topic.
        draft_text: The approved article draft text.
        feedback: Optional feedback from the human reviewer.
    """
    start_time = time.time()
    task_token = None
    logger_token = None

    try:
        task_token, logger_token = set_trace_context(task_id, _log_trace)
        init_tool_budget(task_id)
        update_task(task_id, status="processing")
        _log_trace(task_id, "Supervisor", "start", input_summary="Phase 2 — Editing approved draft")

        task_data = get_task(task_id)
        draft_to_edit = draft_text or (task_data.get("article_draft", "") if task_data else "")
        draft_to_edit = _trim_for_prompt(draft_to_edit, ARTICLE_DRAFT_CHAR_LIMIT)
        if not draft_to_edit:
            raise ValueError("No approved draft found for editing")

        editor = create_editor()
        editing_task = create_editing_task(editor)
        trimmed_feedback = _trim_for_prompt(feedback, REWRITE_FEEDBACK_CHAR_LIMIT)

        phase2_crew = Crew(
            agents=[editor],
            tasks=[editing_task],
            process=Process.sequential,
            verbose=True,
        )

        _log_trace(task_id, "Editor", "start", input_summary="Editing approved draft")

        result = _kickoff_with_retry(
            task_id,
            phase2_crew,
            inputs={
                "topic": topic,
                "draft_text": draft_to_edit,
                "reviewer_feedback": trimmed_feedback,
                "custom_instructions": "",
            },
        )
        editing_output = str(result)

        e_tokens_out, e_cost = _estimate_tokens_and_cost(editing_output, is_output=True)
        _log_trace(
            task_id, "Editor", "output",
            output_summary=editing_output[:500],
            tokens_output=e_tokens_out,
            cost_estimate_usd=e_cost,
        )

        final_article, editor_changelog = _parse_editor_output(editing_output)

        if _looks_truncated_article(final_article):
            warning = (
                "POSSIBLE TRUNCATION WARNING: The final article appears to end "
                "mid-sentence or without a clear conclusion. This may be due to "
                "LLM token limits. Consider re-running with a narrower topic or "
                "adjusted token settings (e.g., lower CREW_MAX_TOKENS or shorter drafts)."
            )
            editor_changelog = f"{warning}\n\n{editor_changelog}".strip()
            _log_trace(
                task_id,
                "Supervisor",
                "output",
                input_summary="Truncation heuristic triggered for final article",
                output_summary=warning,
            )

        update_task(
            task_id,
            final_article=final_article,
            editor_changelog=editor_changelog,
        )

        # Evaluation
        _log_trace(task_id, "Supervisor", "start", input_summary="Running evaluation")
        eval_start = time.time()

        research_brief = task_data.get("research_brief", "") if task_data else ""

        evaluation = evaluate_article(topic, research_brief, final_article)

        eval_duration = int((time.time() - eval_start) * 1000)
        _log_trace(
            task_id, "Supervisor", "output",
            input_summary="Evaluation complete",
            output_summary=json.dumps(evaluation)[:500],
            duration_ms=eval_duration,
        )

        total_duration = int((time.time() - start_time) * 1000)
        prev_duration = task_data.get("total_duration_ms", 0) if task_data else 0
        prev_tokens = task_data.get("total_tokens_used", 0) if task_data else 0
        prev_cost = task_data.get("total_cost_usd", 0.0) if task_data else 0.0

        update_task(
            task_id,
            status="completed",
            completed_at=datetime.now(timezone.utc).isoformat(),
            evaluation_json=json.dumps(evaluation),
            total_tokens_used=prev_tokens + e_tokens_out,
            total_cost_usd=prev_cost + e_cost,
            total_duration_ms=prev_duration + total_duration,
        )

        _log_trace(
            task_id, "Supervisor", "output",
            input_summary="Pipeline complete",
            output_summary=f"Phase 2 completed in {total_duration}ms",
            duration_ms=total_duration,
        )

    except Exception as e:
        logger.exception("Phase 2 failed for task %s", task_id)
        duration = int((time.time() - start_time) * 1000)
        _log_trace(task_id, "Supervisor", "error", input_summary=str(e)[:400], duration_ms=duration)
        update_task(
            task_id,
            status="failed",
            error_message=str(e)[:1000],
            completed_at=datetime.now(timezone.utc).isoformat(),
        )
    finally:
        clear_tool_budget(task_id)
        reset_trace_context(task_token, logger_token)


def run_rewrite_crew(task_id: str, topic: str, research_brief: str, feedback: str) -> None:
    """Re-run the Writer with feedback after a rejection, then pause again.

    Args:
        task_id: The task ID for tracking.
        topic: The original content topic.
        research_brief: The original research brief.
        feedback: Human reviewer feedback for the rewrite.
    """
    start_time = time.time()
    task_token = None
    logger_token = None

    try:
        task_token, logger_token = set_trace_context(task_id, _log_trace)
        init_tool_budget(task_id)
        update_task(task_id, status="processing")
        _log_trace(task_id, "Supervisor", "start", input_summary=f"Rewriting with feedback: {feedback[:200]}")

        task_data = get_task(task_id)
        research_context = research_brief or (task_data.get("research_brief", "") if task_data else "")
        research_context = _trim_for_prompt(research_context, RESEARCH_BRIEF_CHAR_LIMIT)
        if not research_context:
            raise ValueError("No research brief found for rewrite")

        writer = create_writer()
        writing_task = create_writing_task(writer)
        trimmed_feedback = _trim_for_prompt(feedback, REWRITE_FEEDBACK_CHAR_LIMIT)

        rewrite_crew = Crew(
            agents=[writer],
            tasks=[writing_task],
            process=Process.sequential,
            verbose=True,
        )

        _log_trace(task_id, "Writer", "start", input_summary=f"Rewriting with feedback: {feedback[:200]}")

        result = _kickoff_with_retry(
            task_id,
            rewrite_crew,
            inputs={
                "topic": topic,
                "research_brief": research_context,
                "rewrite_feedback": trimmed_feedback,
                "custom_instructions": "",
            },
        )
        writing_output = str(result)
        trimmed_writing_output = _trim_for_prompt(writing_output, ARTICLE_DRAFT_CHAR_LIMIT)

        w_tokens_out, w_cost = _estimate_tokens_and_cost(trimmed_writing_output, is_output=True)
        _log_trace(
            task_id, "Writer", "output",
            output_summary=trimmed_writing_output[:500],
            tokens_output=w_tokens_out,
            cost_estimate_usd=w_cost,
        )

        duration = int((time.time() - start_time) * 1000)
        prev_duration = task_data.get("total_duration_ms", 0) if task_data else 0
        prev_tokens = task_data.get("total_tokens_used", 0) if task_data else 0
        prev_cost = task_data.get("total_cost_usd", 0.0) if task_data else 0.0

        update_task(
            task_id,
            status="awaiting_approval",
            article_draft=trimmed_writing_output,
            total_duration_ms=prev_duration + duration,
            total_tokens_used=prev_tokens + w_tokens_out,
            total_cost_usd=prev_cost + w_cost,
        )

        _log_trace(
            task_id, "Supervisor", "output",
            input_summary="Rewrite complete — awaiting approval again",
            duration_ms=duration,
        )

    except Exception as e:
        logger.exception("Rewrite failed for task %s", task_id)
        duration = int((time.time() - start_time) * 1000)
        _log_trace(task_id, "Supervisor", "error", input_summary=str(e)[:400], duration_ms=duration)
        update_task(
            task_id,
            status="failed",
            error_message=str(e)[:1000],
            completed_at=datetime.now(timezone.utc).isoformat(),
        )
    finally:
        clear_tool_budget(task_id)
        reset_trace_context(task_token, logger_token)


def _parse_editor_output(output: str) -> tuple[str, str]:
    """Parse the editor's output into final article and changelog.

    Args:
        output: Raw editor output containing article and changelog sections.

    Returns:
        Tuple of (final_article, editor_changelog).
    """
    if not output:
        return "", ""

    marker = "EDITOR'S CHANGELOG"
    lower_output = output.lower()
    lower_marker = marker.lower()

    if lower_marker in lower_output:
        idx = lower_output.index(lower_marker)
        article_section = output[:idx]
        changelog_section = output[idx:]
        final_article = article_section.replace("# FINAL ARTICLE", "").strip()
        editor_changelog = changelog_section.strip()
    else:
        # If the expected changelog header is missing, treat the entire output
        # as the final article rather than trying to infer boundaries from '---'.
        final_article = output.strip()
        editor_changelog = ""

    return final_article, editor_changelog


def _looks_truncated_article(text: str) -> bool:
    """Best-effort heuristic to detect if an article likely ended mid-thought.

    This does not attempt to be perfect; it simply flags suspicious cases where
    the article is long enough to be complete but lacks normal sentence-final
    punctuation or a clear conclusion section.
    """
    if not text:
        return False

    stripped = text.rstrip()
    if not stripped:
        return False

    lowered = stripped.lower()
    has_conclusion = "## conclusion" in lowered or "\nconclusion\n" in lowered

    # If we see a conclusion heading and the article ends on proper punctuation,
    # we assume it is complete.
    if has_conclusion and stripped[-1] in ".?!\"'":
        return False

    # Otherwise, if the article is fairly long but does not end with typical
    # sentence punctuation, treat it as likely truncated.
    threshold = max(1200, int(os.getenv("ARTICLE_TRUNCATION_WARN_THRESHOLD", "1800")))
    if len(stripped) >= threshold and stripped[-1] not in ".?!\"'":
        return True

    return False
