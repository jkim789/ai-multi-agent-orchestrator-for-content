"""Tests for the evaluation system."""

import json
import pytest
from unittest.mock import patch, MagicMock
import httpx

from evaluation.evaluator import evaluate_article, _fallback_scores


class TestFallbackScores:
    """Tests for fallback score generation."""

    def test_fallback_returns_all_dimensions(self):
        """Fallback scores include all required dimensions."""
        result = _fallback_scores("test error")
        assert "relevance" in result
        assert "completeness" in result
        assert "source_attribution" in result
        assert "writing_quality" in result
        assert "overall" in result

    def test_fallback_scores_are_zero(self):
        """Fallback scores are all 0."""
        result = _fallback_scores("error reason")
        assert result["relevance"]["score"] == 0
        assert result["completeness"]["score"] == 0
        assert result["source_attribution"]["score"] == 0
        assert result["writing_quality"]["score"] == 0
        assert result["overall"]["score"] == 0

    def test_fallback_includes_reason(self):
        """Fallback justifications include the error reason."""
        reason = "API connection failed"
        result = _fallback_scores(reason)
        assert result["relevance"]["justification"] == reason


class TestEvaluateArticle:
    """Tests for the main evaluation function."""

    @patch.dict("os.environ", {"GROQ_API_KEY": "test-key"})
    @patch("evaluation.evaluator.httpx.post")
    def test_evaluate_returns_valid_scores(self, mock_post):
        """Evaluation returns valid scores in 0-100 range with all fields."""
        payload = {
            "choices": [{
                "message": {
                    "content": json.dumps({
                        "relevance": {"score": 90, "justification": "Highly relevant"},
                        "completeness": {"score": 85, "justification": "Good coverage"},
                        "source_attribution": {"score": 78, "justification": "Most claims cited"},
                        "writing_quality": {"score": 92, "justification": "Well written"},
                    })
                }
            }],
            "usage": {"prompt_tokens": 500, "completion_tokens": 200},
        }
        mock_response = MagicMock()
        mock_response.json.return_value = payload
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        result = evaluate_article("AI in 2026", "Research brief...", "Final article...")

        assert 0 <= result["relevance"]["score"] <= 100
        assert 0 <= result["completeness"]["score"] <= 100
        assert 0 <= result["source_attribution"]["score"] <= 100
        assert 0 <= result["writing_quality"]["score"] <= 100
        assert "overall" in result
        assert 0 <= result["overall"]["score"] <= 100

    @patch.dict("os.environ", {"GROQ_API_KEY": "test-key"})
    @patch("evaluation.evaluator.httpx.post")
    def test_overall_is_weighted_average(self, mock_post):
        """Overall score is correctly calculated as weighted average."""
        scores = {
            "relevance": {"score": 100, "justification": ""},
            "completeness": {"score": 80, "justification": ""},
            "source_attribution": {"score": 60, "justification": ""},
            "writing_quality": {"score": 40, "justification": ""},
        }
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": json.dumps(scores)}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 100},
        }
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        result = evaluate_article("topic", "research", "article")

        expected = (100 * 0.30) + (80 * 0.25) + (60 * 0.20) + (40 * 0.25)
        assert result["overall"]["score"] == expected

    @patch.dict("os.environ", {"GROQ_API_KEY": "test-key"})
    @patch("evaluation.evaluator.httpx.post")
    def test_handles_json_parse_error(self, mock_post):
        """Returns fallback scores when API returns invalid JSON."""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "not valid json"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        result = evaluate_article("topic", "research", "article")
        assert result["relevance"]["score"] == 0
        assert "JSON" in result["relevance"]["justification"]

    @patch.dict("os.environ", {"GROQ_API_KEY": "test-key"})
    @patch("evaluation.evaluator.httpx.post")
    def test_handles_api_error(self, mock_post):
        """Returns fallback scores on API error."""
        request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        response = httpx.Response(429, request=request)
        mock_post.side_effect = httpx.HTTPStatusError(
            message="rate limit",
            request=request,
            response=response,
        )

        result = evaluate_article("topic", "research", "article")
        assert result["overall"]["score"] == 0

    @patch.dict("os.environ", {"GROQ_API_KEY": ""})
    def test_handles_missing_api_key(self):
        """Returns fallback scores when GROQ_API_KEY is missing."""
        result = evaluate_article("topic", "research", "article")
        assert result["overall"]["score"] == 0
        assert "GROQ_API_KEY" in result["overall"]["justification"]
