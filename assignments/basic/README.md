# Basic/Legacy Agents - Without HITL

This folder contains **early prototype and basic agents** - these do NOT implement Human-in-the-Loop (HITL) middleware. They are fully autonomous agents.

## Files

| File | Description | Middleware |
|------|-------------|------------|
| `agent_cli.py` | Simple CLI chat with weather/time tools | None |
| `research_agent.py` | Early incomplete prototype | None (broken) |
| `research_agent_v2.py` | Basic research agent with MemorySaver | Memory only |

## Key Differences from Assignment 4

| Feature | Basic Agents | Assignment 4 (HITL) |
|---------|--------------|---------------------|
| Human Approval | ❌ No | ✅ Yes |
| Tool Editing | ❌ No | ✅ Yes |
| Tool Rejection | ❌ No | ✅ Yes |
| Checkpointing | In-memory (v2) or none | SQLite persistent |
| Interrupt Flow | ❌ No | ✅ Yes |

## Note

These files are kept for learning/参考 purposes to show the evolution from basic autonomous agents to human-in-the-loop systems. They are NOT the Assignment 4 solution.

## How to Run (for reference)

```bash
# Basic CLI
python assignments/basic/agent_cli.py

# Research agent v2
python assignments/basic/research_agent_v2.py
```