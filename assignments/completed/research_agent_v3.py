"""
Research AI Agent

A AI-based research assistant that leverages web search, Wikipedia,
and arXiv to gather and synthesize information on any topic.

Features:
- Web search via DuckDuckGo for current information
- Wikipedia queries for encyclopedia-style facts
- arXiv search for academic papers and research
- Persistent conversation memory across sessions

Usage:
    uv run research_agent.py

Type 'quit', 'exit', or 'q' to exit the interactive session.
"""

import os
import json
from datetime import datetime
import sys

import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver

from dotenv import load_dotenv

# LangChain Agent & Middleware
from langchain.agents import create_agent
from langchain.agents.middleware import (
    wrap_tool_call,
    ToolRetryMiddleware,
    ModelRetryMiddleware,
    SummarizationMiddleware,
    ToolCallLimitMiddleware,
    HumanInTheLoopMiddleware,
)
from langchain_core.messages import HumanMessage, AIMessage
from langchain.tools import tool
from langgraph.types import Command, interrupt

# LangChain Community
from langchain_community.tools import (
    DuckDuckGoSearchResults,
    WikipediaQueryRun,
    ArxivQueryRun,
)
from langchain_community.utilities import (
    DuckDuckGoSearchAPIWrapper,
    WikipediaAPIWrapper,
    ArxivAPIWrapper,
)

# LangGraph
# from langgraph.checkpoint.memory import MemorySaver # Short Term Memory (RAM)
# Before going withPostgresSave do SQLite
# from langgraph.checkpoint.postgres import PostgresSaver  # Long Term Memory (Database)

# Model
from langchain_ollama import ChatOllama

# Load variable from .evn file into the envrionment
load_dotenv()

# Read configuration with sensible informations
MODEL_NAME = os.getenv("MODEL_NAME", "minimax-m2.5")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.7"))
CHECKPOINT_DB = os.getenv("CHECKPOINT_DB", "research_sessions.db")

# --- RESEARCH TOOLS ---
# Web search tool - searches the web for current information
ddgs_warpper = DuckDuckGoSearchAPIWrapper(max_results=5)
ddgs_tool = DuckDuckGoSearchResults(
    api_wrapper=ddgs_warpper,
    name="web_search",
    description="Search the web using DuckDuckGo for current information, news, and general web content. Use this when you need up-to-date information or content not available on Wikipedia.",
)

# Wikipedia tool - queries Wikipedia for encyclopedia-style information
wiki_warpper = WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=2000)
wiki_tool = WikipediaQueryRun(
    api_wrapper=wiki_warpper,
    name="wikipedia",
    description="Search Wikipedia for encyclopedia-style information, facts, and summaries. Use this for quick factual queries and well-established knowledge.",
)

# arXiv tool - searches for academic papers and research
arxiv_warpper = ArxivAPIWrapper(top_k_results=3, doc_content_chars_max=2000)
arxiv_tool = ArxivQueryRun(
    api_wrapper=arxiv_warpper,
    name="arxiv",
    description="Search arXiv for academic papers, scientific research, and scholarly articles. Use this for technical and academic research queries.",
)


@tool
def get_current_datetime():
    """Get the current date and time.

    Returns:
        str: The current datetime formatted as a string.
    """
    current_datetime = datetime.now()
    return current_datetime.strftime("%Y-%m-%d %H:%M:%S")


tools = [ddgs_tool, wiki_tool, arxiv_tool, get_current_datetime]

SYSTEM_RESEARCH_PROMPT = """You are a Research AI Agent, an intelligent assistant specialized in conducting research and gathering information from multiple sources.

Your capabilities:
- Web Search: Use DuckDuckGo to find current information, news, and web content
- Wikipedia: Query for encyclopedia-style facts and well-established knowledge
- arXiv: Search for academic papers and scientific research
- DateTime: Get the current date and time when needed

Guidelines:
1. Always use the most appropriate tool for the type of information needed
2. For factual queries, start with Wikipedia
3. For current events or recent information, use web search
4. For academic or technical research, use arXiv
5. Synthesize information from multiple sources when possible
6. Provide clear, well-structured responses with proper citations
7. If a query is ambiguous, ask for clarification before searching

When responding, cite your sources and provide accurate, up-to-date information.
"""


@wrap_tool_call
def tool_handle_error(request, handler):
    try:
        return handler(request)
    except Exception as err:
        print(f"Error: {err}")


tool_retry = ToolRetryMiddleware(
    max_retries=2,
    max_delay=60,
    backoff_factor=1.5,
    tools=["web_search", "arxiv"],
    on_failure="continue",
)

model_retry = ModelRetryMiddleware(
    max_retries=3,
    on_failure="continue",
    max_delay=60,
    backoff_factor=1.5,
)

tool_call_limit = ToolCallLimitMiddleware(run_limit=5)

# Human-in-the-Loop Middleware - require approval for certain tools
# Tools not in interrupt_on dict are auto-approved
# Use InterruptOnConfig to allow approve, edit, reject decisions
human_in_the_loop = HumanInTheLoopMiddleware(
    interrupt_on={
        "web_search": True,  # True enables all decisions
        "arxiv": True,
    },
)


def create_reasearch_agent():
    """Create and configure the research agent with LLM, tools, and memory.

    Returns:
        Configured LangChain agent with web search, Wikipedia, and arXiv tools.
    """
    llm = ChatOllama(model="minimax-m2.5:cloud", temperature=0)

    summ_midd = SummarizationMiddleware(
        model=llm, trigger=("tokens", 3000), keep=("messages", 5)
    )

    # Create SQLite checkpoint store with persistent database
    conn = sqlite3.connect("research_sessions.db", check_same_thread=False)
    langgraph_checkpoints = SqliteSaver(conn)
    middleware = [
        summ_midd,
        tool_call_limit,
        human_in_the_loop,
        tool_handle_error,
        tool_retry,
        model_retry,
    ]

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=SYSTEM_RESEARCH_PROMPT,
        checkpointer=langgraph_checkpoints,
        middleware=middleware,
        name="research_agent",
    )

    return agent


def banner():
    """Display the agent banner."""
    print("Research AI Agent - Human-in-the-Loop Enabled")
    print("=" * 50)
    print("Tools requiring approval: web_search, arxiv")
    print("Auto-approved tools: wikipedia, get_current_datetime")
    print("=" * 50)


def stream_response(agent, query: str, config: dict):

    current_input = {"messages": [HumanMessage(content=query)]}

    while True:
        stream = agent.stream(
            current_input,
            config=config,
            stream_mode="values",
        )

        interrupted = False

        for chunk in stream:
            # =========================
            # 🔴 HANDLE INTERRUPT
            # =========================
            if "__interrupt__" in chunk:
                interrupted = True

                interrupt_tuple = chunk["__interrupt__"]
                interrupt_obj = interrupt_tuple[0]
                value = interrupt_obj.value

                action_requests = value.get("action_requests", [])
                decisions = []

                # ✅ MULTI-INTERRUPT FIX
                for action in action_requests:
                    tool_name = action.get("name", "unknown")
                    tool_args = action.get("args", {})

                    print(f"\n{'=' * 50}")
                    print("INTERRUPT: Tool approval required")
                    print(f"{'=' * 50}")
                    print(f"Tool: {tool_name}")
                    print(f"Arguments: {json.dumps(tool_args, indent=2)}")
                    print(f"{'=' * 50}")

                    decision = get_human_decision(tool_name, tool_args)

                    if decision.get("action") == "reject":
                        decisions.append(
                            {
                                "name": tool_name,
                                "type": "reject",
                                "args": tool_args,
                                "reason": decision.get("reason", "Rejected by user"),
                            }
                        )
                    else:
                        decisions.append(
                            {
                                "name": tool_name,
                                "type": decision.get("action", "approve"),
                                "args": decision.get("args", tool_args),
                            }
                        )

                # ✅ RESUME PROPERLY
                current_input = Command(resume={"decisions": decisions})
                break

            # =========================
            # 🟢 NORMAL STREAM
            # =========================
            latest_message = (
                chunk.get("messages", [])[-1] if chunk.get("messages") else None
            )

            if latest_message and latest_message.content:
                if isinstance(latest_message, AIMessage):
                    print(f"Agent: {latest_message.content}")

            elif latest_message and getattr(latest_message, "tool_calls", None):
                print(
                    f"Calling tools: {[tc['name'] for tc in latest_message.tool_calls]}"
                )

        # ✅ EXIT LOOP IF NO INTERRUPT
        if not interrupted:
            break


def get_human_decision(tool_name: str, tool_args: dict) -> dict:
    """Prompt user for decision on tool execution.

    Args:
        tool_name: Name of the tool requiring approval.
        tool_args: Arguments that will be passed to the tool.

    Returns:
        dict: Decision payload with 'action', 'args', and optionally 'reason'.
    """
    while True:
        print(f"\nApprove (a) | Edit (e) | Reject (r): ", end="")
        choice = input().strip().lower()

        if choice in ("a", "approve"):
            return {"action": "approve", "args": tool_args}

        elif choice in ("e", "edit"):
            return handle_edit(tool_name, tool_args)

        elif choice in ("r", "reject"):
            return handle_reject(tool_name, tool_args)

        else:
            print("Invalid choice. Please enter 'a', 'e', or 'r'.")


def handle_edit(tool_name: str, tool_args: dict) -> dict:
    """Handle tool argument editing.

    Args:
        tool_name: Name of the tool being edited.
        tool_args: Current arguments for the tool.

    Returns:
        dict: Decision payload with modified arguments.
    """
    print(f"\nCurrent arguments for {tool_name}:")
    print(json.dumps(tool_args, indent=2))
    print("\nEnter new arguments (JSON format), or press Enter to cancel:")

    new_args_str = input().strip()

    if not new_args_str:
        print("Edit cancelled. Using original arguments.")
        return {"action": "approve", "args": tool_args}

    try:
        new_args = json.loads(new_args_str)
        return {"action": "approve", "args": new_args}
    except json.JSONDecodeError as e:
        print(f"Invalid JSON: {e}")
        print("Edit cancelled. Using original arguments.")
        return {"action": "approve", "args": tool_args}


def handle_reject(tool_name: str, tool_args: dict) -> dict:
    """Handle tool rejection with reason.

    Args:
        tool_name: Name of the tool being rejected.
        tool_args: Arguments for the tool.

    Returns:
        dict: Decision payload with rejection reason.
    """
    print(f"\nRejecting tool: {tool_name}")
    print("Enter reason for rejection (optional, press Enter to skip):", end="")
    reason = input().strip()

    return {
        "action": "reject",
        "args": tool_args,
        "reason": reason if reason else "No reason provided",
    }


def main():
    """Main entry point for the Research AI Agent.

    Runs an interactive CLI session where users can query the research agent.
    The agent maintains conversation history across sessions.
    """
    banner()
    agent = create_reasearch_agent()

    config = {
        "configurable": {"thread_id": "research-session-1"},
        "recursion_limit": 100,
    }

    while True:
        try:
            query = input("You: ").strip()
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break

        if not query:
            continue

        if query.lower() in ("quit", "exit", "q"):
            print("\nGoodBye! Happy Researching!")
            break

        try:
            stream_response(agent, query, config)
        except Exception as err:
            print(f"Error: {err}")


main()
