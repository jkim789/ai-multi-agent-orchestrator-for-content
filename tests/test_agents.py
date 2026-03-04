"""Tests for agent instantiation."""

import pytest
from unittest.mock import patch


class TestAgentInstantiation:
    """Verify each agent can be created without errors."""

    @patch.dict("os.environ", {"GROQ_API_KEY": "test-key"})
    def test_create_researcher(self):
        """Researcher agent can be instantiated with tools."""
        from agents.researcher import create_researcher
        agent = create_researcher()
        assert agent.role == "Senior Research Analyst"
        assert len(agent.tools) == 2

    @patch.dict("os.environ", {"GROQ_API_KEY": "test-key"})
    def test_create_writer(self):
        """Writer agent can be instantiated without tools."""
        from agents.writer import create_writer
        agent = create_writer()
        assert agent.role == "Senior Content Writer"

    @patch.dict("os.environ", {"GROQ_API_KEY": "test-key"})
    def test_create_editor(self):
        """Editor agent can be instantiated without tools."""
        from agents.editor import create_editor
        agent = create_editor()
        assert agent.role == "Senior Editor"

    def test_social_media_placeholder_exists(self):
        """Social media agent placeholder module can be imported."""
        import agents.social_media_agent
        assert agents.social_media_agent.__doc__ is not None
        assert "PLACEHOLDER" in agents.social_media_agent.__doc__
