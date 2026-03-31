# Data Folder

This folder is for additional test data if needed.

## Important: Database Files Stay in Root

The following files **MUST stay in the project root** (they're hard-coded in the app):

| File | Purpose | Location |
|------|---------|----------|
| `research_sessions.db` | SQLite checkpoint DB for LangGraph | Root |
| `research_sessions.db-shm` | SQLite shared memory | Root |
| `research_sessions.db-wal` | SQLite write-ahead log | Root |
| `test.db` | Legacy test database | Root |

These files are created at runtime by the agent for session persistence. Moving them will break the application.