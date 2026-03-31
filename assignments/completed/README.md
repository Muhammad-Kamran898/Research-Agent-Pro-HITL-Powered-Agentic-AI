# Assignment 4: Research Agent Pro - Complete HITL Implementation

This folder contains the **complete Assignment 4 solution** - Research Agent Pro with full Human-in-the-Loop (HITL) implementation.

## Files

| File | Interface | Description |
|------|-----------|-------------|
| `app.py` | Web (Streamlit) | Full HITL web UI with real-time streaming, approve/edit/reject UI |
| `research_agent_v3.py` | CLI | Full HITL command-line interface with terminal-based decisions |

## Assignment 4 Requirements ✅

All requirements fully implemented:

1. **User sends query** → Research question enters the agent
2. **Agent reasons & selects tool** → LLM analyzes via ReAct loop
3. **INTERRUPT** → Execution pauses, state saved to SqliteSaver checkpoint
4. **Human reviews** → Tool name, parameters, context displayed
5. **Decision** → Three-way control: approve / edit / reject
6. **Command(resume=...)** → Restores graph from checkpoint
7. **Tool executes** → Approved/edited runs; rejected skipped
8. **Agent continues** → LLM processes result, answers or selects next tool

## How to Run

```bash
# Web UI
streamlit run assignments/completed/app.py

# CLI
python assignments/completed/research_agent_v3.py
```

## Technology Stack

- Framework: LangChain 1.x
- Graph Engine: LangGraph + SqliteSaver
- LLM: Ollama (minimax-m2.5:cloud)
- Tools: DuckDuckGo, Wikipedia, arXiv
- Interface: CLI + streaming

## HITL Flow

```
User Query → Agent Reasoning → [INTERRUPT] → Human Decision → Command(resume)
                                                            ↓
                                              Tool Executes → Continue/Answer
```

## Tools Requiring Approval

- `web_search` - DuckDuckGo web search
- `arxiv` - Academic papers search

## Auto-Approved Tools

- `wikipedia` - Encyclopedia queries
- `get_current_datetime` - Date/time utility