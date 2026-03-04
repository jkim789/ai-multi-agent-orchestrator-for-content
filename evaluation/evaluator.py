"""LLM-as-judge evaluation system for content quality assessment.

Sends the original topic, research brief, and final article to Groq
for scoring across multiple dimensions.
"""

import json
import logging
import os
import time

import httpx

logger = logging.getLogger(__name__)
GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
EVAL_MODEL = os.getenv("EVAL_MODEL", "openai/gpt-oss-120b")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
EVAL_OPENROUTER_MODEL = os.getenv("EVAL_OPENROUTER_MODEL", "openrouter/auto")
EVAL_RESEARCH_BRIEF_CHAR_LIMIT = max(400, int(os.getenv("EVAL_RESEARCH_BRIEF_CHAR_LIMIT", "1800")))
EVAL_FINAL_ARTICLE_CHAR_LIMIT = max(600, int(os.getenv("EVAL_FINAL_ARTICLE_CHAR_LIMIT", "2600")))
EVAL_MAX_TOKENS = max(200, int(os.getenv("EVAL_MAX_TOKENS", "500")))
GROQ_RATE_LIMIT_MAX_RETRIES = int(os.getenv("GROQ_RATE_LIMIT_MAX_RETRIES", "2"))
GROQ_RATE_LIMIT_BASE_DELAY_SECONDS = float(os.getenv("GROQ_RATE_LIMIT_BASE_DELAY_SECONDS", "12"))
GROQ_RATE_LIMIT_MAX_DELAY_SECONDS = float(os.getenv("GROQ_RATE_LIMIT_MAX_DELAY_SECONDS", "45"))

EVALUATION_PROMPT = """You are a content quality evaluator. Score the following article on four dimensions.

## Original Topic
{topic}

## Research Brief (what the article should be based on)
{research_brief}

## Final Article
{final_article}

## Scoring Instructions

Score each dimension from 0 to 100:

1. **Relevance** (weight: 0.30): Does the article match the user's original topic? Is it focused and on-point?
2. **Completeness** (weight: 0.25): Does it cover the topic thoroughly using the research? Are key findings included?
3. **Source Attribution** (weight: 0.20): Are claims backed by cited sources from the research brief? Are URLs present?
4. **Writing Quality** (weight: 0.25): Grammar, clarity, structure, readability, professional tone.

Respond with ONLY valid JSON in this exact format (no markdown, no explanation):
{{
    "relevance": {{"score": <0-100>, "justification": "<1-2 sentences>"}},
    "completeness": {{"score": <0-100>, "justification": "<1-2 sentences>"}},
    "source_attribution": {{"score": <0-100>, "justification": "<1-2 sentences>"}},
    "writing_quality": {{"score": <0-100>, "justification": "<1-2 sentences>"}}
}}"""


def _is_rate_limit_status(error: httpx.HTTPStatusError) -> bool:
    """Return True if the HTTP error looks like a rate limit or quota issue."""
    status = error.response.status_code if error.response is not None else None
    if status in (413, 429):
        return True
    message = str(error).lower()
    return "rate limit" in message or "too many requests" in message


def _calculate_retry_delay(attempt: int) -> float:
    """Exponential backoff bounded by configured max delay."""
    delay = GROQ_RATE_LIMIT_BASE_DELAY_SECONDS * (2 ** attempt)
    return min(delay, GROQ_RATE_LIMIT_MAX_DELAY_SECONDS)


def evaluate_article(topic: str, research_brief: str, final_article: str) -> dict:
    """Evaluate a final article using Groq as an LLM judge.

    Scores the article on relevance, completeness, source attribution,
    and writing quality. Calculates a weighted overall score.

    Args:
        topic: The original user topic.
        research_brief: The research brief the article was based on.
        final_article: The final polished article to evaluate.

    Returns:
        Dictionary with individual dimension scores, justifications,
        and weighted overall score.
    """
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()

    if not groq_key and not openrouter_key:
        return _fallback_scores("No evaluation API keys configured")

    prompt = EVALUATION_PROMPT.format(
        topic=topic,
        research_brief=research_brief[:EVAL_RESEARCH_BRIEF_CHAR_LIMIT],
        final_article=final_article[:EVAL_FINAL_ARTICLE_CHAR_LIMIT],
    )

    providers: list[tuple[str, str, str, str]] = []
    if openrouter_key:
        providers.append(("OpenRouter", OPENROUTER_BASE_URL, openrouter_key, EVAL_OPENROUTER_MODEL))
    if groq_key:
        providers.append(("Groq", GROQ_BASE_URL, groq_key, EVAL_MODEL))

    last_error_reason = ""

    for name, base_url, api_key, model in providers:
        try:
            attempt = 0
            while True:
                try:
                    response = httpx.post(
                        f"{base_url}/chat/completions",
                        headers={
                            "Authorization": f"Bearer {api_key}",
                            "Content-Type": "application/json",
                        },
                        json={
                            "model": model,
                            "temperature": 0.1,
                            "max_tokens": EVAL_MAX_TOKENS,
                            "response_format": {"type": "json_object"},
                            "messages": [{"role": "user", "content": prompt}],
                        },
                        timeout=45.0,
                    )
                    response.raise_for_status()
                    break
                except httpx.HTTPStatusError as e:
                    # Apply backoff only for rate limits; otherwise fail fast.
                    if not _is_rate_limit_status(e) or attempt >= GROQ_RATE_LIMIT_MAX_RETRIES:
                        raise
                    delay = _calculate_retry_delay(attempt)
                    logger.warning(
                        "%s rate limit/quota during evaluation, retrying in %.1fs (attempt %d/%d)",
                        name,
                        delay,
                        attempt + 1,
                        GROQ_RATE_LIMIT_MAX_RETRIES,
                    )
                    time.sleep(delay)
                    attempt += 1

            data = response.json()

            response_text = (
                data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
                .strip()
            )
            if not response_text:
                raise ValueError(f"No evaluation content returned by {name} API")

            # Clean any markdown wrapping
            if response_text.startswith("```"):
                response_text = response_text.split("\n", 1)[1] if "\n" in response_text else response_text
                if response_text.endswith("```"):
                    response_text = response_text[:-3]
                response_text = response_text.strip()

            scores = json.loads(response_text)

            # Calculate weighted overall
            overall_score = (
                scores["relevance"]["score"] * 0.30
                + scores["completeness"]["score"] * 0.25
                + scores["source_attribution"]["score"] * 0.20
                + scores["writing_quality"]["score"] * 0.25
            )

            scores["overall"] = {
                "score": round(overall_score, 1),
                "justification": f"Weighted average of all dimension scores (evaluated via {name}).",
            }

            usage = data.get("usage", {})
            if usage:
                scores["_token_usage"] = {
                    "input_tokens": usage.get("prompt_tokens"),
                    "output_tokens": usage.get("completion_tokens"),
                }

            return scores

        except json.JSONDecodeError as e:
            logger.error("Failed to parse evaluation response from %s as JSON: %s", name, e)
            last_error_reason = f"{name} returned invalid JSON"
        except httpx.HTTPStatusError as e:
            logger.error("%s API status error during evaluation: %s", name, e)
            last_error_reason = f"{name} API status error: {str(e)[:200]}"
        except httpx.RequestError as e:
            logger.error("%s API network error during evaluation: %s", name, e)
            last_error_reason = f"{name} API network error: {str(e)[:200]}"
        except Exception as e:
            logger.error("Unexpected error during evaluation via %s: %s", name, e)
            last_error_reason = f"{name} evaluation error: {str(e)[:200]}"

    return _fallback_scores(last_error_reason or "Evaluation failed for all providers")


def _fallback_scores(reason: str) -> dict:
    """Return fallback scores when evaluation fails.

    Args:
        reason: Description of why evaluation failed.

    Returns:
        Dictionary with zero scores and error justification.
    """
    return {
        "relevance": {"score": 0, "justification": reason},
        "completeness": {"score": 0, "justification": reason},
        "source_attribution": {"score": 0, "justification": reason},
        "writing_quality": {"score": 0, "justification": reason},
        "overall": {"score": 0, "justification": reason},
    }
