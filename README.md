# AI Multi-Agent Orchestrator for Content Creation

> Multi-agent system with supervisor coordination, MCP tool integration, automated evaluation, and human-in-the-loop controls — powered by CrewAI with OpenRouter-first LLMs and Groq fallback.

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)
![CrewAI](https://img.shields.io/badge/CrewAI-Orchestration-orange)
![MCP](https://img.shields.io/badge/MCP-Tool_Integration-purple)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green?logo=fastapi)
![Groq API](https://img.shields.io/badge/Groq_API-LLM_Fallback-red)
![Docker](https://img.shields.io/badge/Docker-Deployment-blue?logo=docker)

**Live Demo:** [agents.cognurix.com](https://agents.cognurix.com)

---

## What It Does

A content creation pipeline where specialized AI agents collaborate under a supervisor to research topics, write articles, and polish them to publication quality. Users submit a topic and receive a fully researched, written, and edited article — with complete visibility into every agent's actions, tool calls, and quality scores.

## Key Features

- **Multi-Agent Orchestration** — Supervisor coordinates Researcher, Writer, and Editor agents via phased CrewAI execution
- **MCP Tool Integration** — Researcher uses web search and URL fetching via Model Context Protocol (MCP) standard
- **LLM-as-Judge Evaluation** — Automated scoring on relevance, completeness, source attribution, and writing quality
- **Human-in-the-Loop Controls** — Optional approval gate between writing and editing phases with feedback loop
- **Observable Traces** — Full timeline of every agent action, tool call, input/output, and duration
- **Rate Limiting** — Per-IP request throttling on write endpoints to prevent task spam
- **Real-Time Dashboard** — Dark mode UI with live polling, trace timeline, and evaluation breakdowns

## How It Works

```mermaid
flowchart TD
    A[User submits topic] --> B[Supervisor creates execution plan]
    B --> C[Researcher searches web via MCP tools]
    C --> D[Research Brief with findings, stats, sources]
    D --> E[Writer creates article from research]
    E --> F{Human approval required?}
    F -->|Yes| G[Dashboard shows draft for review]
    G -->|Approved| H[Editor polishes article]
    G -->|Rejected| E
    F -->|No| H
    H --> I[Final article + changelog]
    I --> J[Evaluation engine scores output]
    J --> K[Results displayed on dashboard]
```

### Agent Pipeline

1. **Researcher** — Uses web search (via MCP) to find current information, statistics, and expert opinions. Returns a structured research brief with cited sources.
2. **Writer** — Transforms the research brief into a 600-900 word article with clear structure and source attribution.
3. **Editor** — Polishes grammar, style, clarity, and tone. Produces the final version with a detailed changelog.
4. **Supervisor** — Orchestration layer that runs strict phase handoffs (Research -> Write -> Edit) with human approval gates.

## Architecture

```
USER (Browser) ──HTTP──▶ FastAPI Backend ──▶ CrewAI Orchestration Layer
                              │                        │
                              │               ┌────────┴─────────┐
                              │               │   SUPERVISOR     │
                              │               │   (Manager)      │
                              │               └──┬─────┬─────┬───┘
                              │                  │     │     │
                              │                  ▼     ▼     ▼
                              │            ┌─────┐ ┌─────┐ ┌─────┐
                              │            │RSRCH│ │WRITE│ │EDIT │
                              │            └──┬──┘ └─────┘ └─────┘
                              │               │
                              │               ▼
                              │          MCP SERVERS
                              │          ├─ web_search()
                              │          └─ fetch_url()
                              │
                              ▼
                         SQLite Database
```

## Quick Start

```bash
# Clone the repository
git clone https://github.com/jkim789/ai-multi-agent-orchestrator.git
cd ai-multi-agent-orchestrator

# Set up environment variables
cp .env.example .env
# Edit .env with your OPENROUTER_API_KEY (recommended) and/or GROQ_API_KEY (fallback),
# plus SERPER_API_KEY (optional for Google-quality search).
# Optional: tune GROQ_BASE_URL / OPENROUTER_BASE_URL and request/token safeguards:
# RATE_LIMIT_MAX_REQUESTS, WEB_SEARCH_MAX_RESULTS, FETCH_URL_CHAR_LIMIT,
# TOOL_OUTPUT_CHAR_LIMIT, RESEARCHER_MAX_ITER, RESEARCH_TOOL_CALL_LIMIT,
# CREW_MAX_TOKENS, EVAL_MAX_TOKENS, and GROQ_RATE_LIMIT_* retry settings.
# For demo access control, set APP_ACCESS_CODE to a short passcode string.

# Run with Docker
docker-compose up --build

# Or run locally
pip install -r requirements.txt
python main.py
```

Dashboard: [http://localhost:8011](http://localhost:8011)
API Docs: [http://localhost:8011/docs](http://localhost:8011/docs)

If runs fail with Groq `413`/`429` TPM errors, lower token pressure first (smaller `FETCH_URL_CHAR_LIMIT`,
smaller `WEB_SEARCH_MAX_RESULTS`, lower `RESEARCHER_MAX_ITER`/`RESEARCH_TOOL_CALL_LIMIT`) instead of only increasing app request rate limits.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/tasks` | Submit a new content creation task |
| GET | `/api/tasks` | List all tasks |
| GET | `/api/tasks/{id}` | Get full task details |
| GET | `/api/tasks/{id}/traces` | Get agent trace timeline |
| POST | `/api/tasks/{id}/approve` | Approve a draft |
| POST | `/api/tasks/{id}/reject` | Reject a draft with feedback |
| GET | `/api/health` | Health check |

## Project Structure

```
├── main.py                  # FastAPI application
├── crew.py                  # CrewAI orchestration layer
├── agents/
│   ├── researcher.py        # Web research agent
│   ├── writer.py            # Content writing agent
│   ├── editor.py            # Editing and polishing agent
│   └── social_media_agent.py  # Placeholder for future agent
├── tasks/
│   └── content_tasks.py     # CrewAI task definitions
├── tools/
│   └── mcp_tools.py         # CrewAI-compatible MCP tool wrappers
├── mcp_servers/
│   └── research_tools.py    # Standalone MCP server (web_search, fetch_url)
├── evaluation/
│   └── evaluator.py         # LLM-as-judge evaluation engine
├── database/
│   └── db.py                # SQLite database layer
├── models/
│   ├── llm_config.py         # OpenRouter-first, Groq-fallback CrewAI LLM setup
│   └── schemas.py           # Pydantic request/response models
├── frontend/
│   └── index.html           # Dashboard (Tailwind CSS, dark mode)
└── tests/
    ├── test_api.py           # API endpoint tests
    ├── test_agents.py        # Agent instantiation tests
    ├── test_evaluation.py    # Evaluation system tests
    └── test_mcp_tools.py     # MCP tool tests
```

## Evaluation Dimensions

| Metric | Weight | What It Measures |
|--------|--------|------------------|
| Relevance | 30% | Article matches the user's original topic |
| Completeness | 25% | Thorough coverage using research findings |
| Source Attribution | 20% | Claims backed by cited sources |
| Writing Quality | 25% | Grammar, clarity, structure, readability |

## Future Roadmap

- **Social Media Agent** — Generate platform-specific posts (Twitter threads, LinkedIn, Instagram) from published articles
- **Additional MCP Tools** — Code execution, image generation, database queries
- **Multi-topic Campaigns** — Batch content creation with consistent messaging
- **A/B Content Variants** — Generate multiple versions for testing

## Tech Stack

- **CrewAI** — Multi-agent orchestration framework
- **MCP (Model Context Protocol)** — Standardized AI tool integration
- **OpenRouter + Groq API** — LLM providers (OpenRouter primary, Groq fallback via OpenAI-compatible API)
- **FastAPI** — REST API backend
- **SQLite** — Persistent storage
- **Tailwind CSS** — Frontend styling
- **Docker** — Containerized deployment
