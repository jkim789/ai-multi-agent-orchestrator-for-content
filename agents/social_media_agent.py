"""
Social Media Agent (Future Implementation)

This agent will take the final edited article and generate platform-specific
social media content for distribution.

Planned platforms:
- Twitter/X: Thread format, 280 char limit per tweet
- LinkedIn: Professional tone, approximately 300 words
- Instagram: Casual tone, hashtags, shorter format

Integration point: After Editor agent in the CrewAI task sequence.
Will use the same CrewAI Agent pattern as Researcher, Writer, and Editor.

Status: PLACEHOLDER — Infrastructure ready, implementation pending.
"""

# from crewai import Agent
#
# def create_social_media_agent():
#     return Agent(
#         role="Social Media Content Strategist",
#         goal="Transform articles into engaging platform-specific social media content",
#         backstory="...",
#         llm="openai/gpt-oss-120b"
#     )
