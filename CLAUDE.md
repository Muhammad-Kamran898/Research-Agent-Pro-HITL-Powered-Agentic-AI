# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a LangChain/LangGraph AI Agent project with both CLI and Streamlit web UI interfaces. The agent is a Research AI Agent that can search the web (DuckDuckGo), Wikipedia, and arXiv, with Human-in-the-Loop (HITL) capabilities allowing users to approve, edit, or reject tool calls.

## Commands

### Running the Application

```bash
# Web UI (Streamlit)
streamlit run app.py

# CLI interface
python agent_cli.py
```

### Environment Variables

Create a `.env` file from `.env.example`:
- `MODEL_NAME` - Ollama model (default: llama3.2)
- `TEMPERATURE` - LLM temperature (default: 0.7)
- `MAX_TURNS` - CLI chat history limit (default: 5)

### Dependencies

Install via `pip install -r requirements.txt` or `uv sync` (project uses uv for dependency management).

## Architecture

### Core Components

1. **Agent Creation** - Uses `langchain.agents.create_agent()` with LangGraph
2. **Middleware Stack** - Applied in order:
   - `SummarizationMiddleware` - Compresses long conversations
   - `ToolCallLimitMiddleware` - Limits tool calls per run
   - `HumanInTheLoopMiddleware` - Interrupts for user approval
   - `ToolRetryMiddleware` - Retries failed tool calls
   - `ModelRetryMiddleware` - Retries failed LLM calls
3. **Checkpointing** - SQLite-based via `langgraph.checkpoint.sqlite.SqliteSaver`
4. **Tools** - web_search (DuckDuckGo), wikipedia, arxiv, get_current_datetime

### File Structure

- `app.py` - Streamlit web UI with HITL workflow, streaming, interrupt handling
- `agent_cli.py` - Simple CLI chat interface
- `research_agent*.py` - Research agent variants (exercise files)
- `notebooks/` - Jupyter notebooks with exercises

### Session Persistence

The app uses SQLite (`research_sessions.db`) for checkpointing. Each session has a thread_id (`research-session-1` by default). The database supports resume after interrupts.