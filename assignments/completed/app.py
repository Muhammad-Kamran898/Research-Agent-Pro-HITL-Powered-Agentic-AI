"""
Streamlit Web UI for HITL Research AI Agent

A user-friendly web interface for the Human-in-the-Loop Research AI Agent.
Features real-time streaming, interrupt handling, and tool approval workflow.

Usage:
    streamlit run app.py
"""

import os
import json
import sqlite3
import threading
from datetime import datetime
from typing import Any, Generator, Optional

import streamlit as st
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
from langgraph.types import Command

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

# LangGraph Checkpointing
from langgraph.checkpoint.sqlite import SqliteSaver

# Model
from langchain_ollama import ChatOllama

# Load environment variables
load_dotenv()

# ============================================================
# CONFIGURATION
# ============================================================
MODEL_NAME = os.getenv("MODEL_NAME", "minimax-m2.5")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.7"))
CHECKPOINT_DB = os.getenv("CHECKPOINT_DB", "research_sessions.db")
THREAD_ID = "research-session-1"

# ============================================================
# TOOL DEFINITIONS
# ============================================================
ddgs_wrapper = DuckDuckGoSearchAPIWrapper(max_results=5)
ddgs_tool = DuckDuckGoSearchResults(
    api_wrapper=ddgs_wrapper,
    name="web_search",
    description="Search the web using DuckDuckGo for current information, news, and general web content. Use this when you need up-to-date information or content not available on Wikipedia.",
)

wiki_wrapper = WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=2000)
wiki_tool = WikipediaQueryRun(
    api_wrapper=wiki_wrapper,
    name="wikipedia",
    description="Search Wikipedia for encyclopedia-style information, facts, and summaries. Use this for quick factual queries and well-established knowledge.",
)

arxiv_wrapper = ArxivAPIWrapper(top_k_results=3, doc_content_chars_max=2000)
arxiv_tool = ArxivQueryRun(
    api_wrapper=arxiv_wrapper,
    name="arxiv",
    description="Search arXiv for academic papers, scientific research, and scholarly articles. Use this for technical and academic research queries.",
)


@tool
def get_current_datetime() -> str:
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

# ============================================================
# MIDDLEWARE CONFIGURATION
# ============================================================


@wrap_tool_call
def tool_handle_error(request, handler):
    """Error handler for tool calls."""
    try:
        return handler(request)
    except Exception as err:
        return {"error": str(err)}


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

# Human-in-the-Loop Middleware
human_in_the_loop = HumanInTheLoopMiddleware(
    interrupt_on={
        "web_search": True,
        "arxiv": True,
    },
)


# ============================================================
# AGENT INITIALIZATION
# ============================================================
@st.cache_resource
def create_research_agent():
    """Create and configure the research agent with LLM, tools, and memory."""
    llm = ChatOllama(model="llama3.2", temperature=0)

    summ_midd = SummarizationMiddleware(
        model=llm, trigger=("tokens", 3000), keep=("messages", 5)
    )

    # Create SQLite checkpoint store
    conn = sqlite3.connect(CHECKPOINT_DB, check_same_thread=False)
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

    return agent, conn


def get_agent_config():
    """Get the agent configuration dict."""
    return {
        "configurable": {"thread_id": THREAD_ID},
        "recursion_limit": 100,
    }


# ============================================================
# STREAM HANDLING
# ============================================================
class AgentStreamHandler:
    """Handler for streaming agent responses and handling interrupts."""

    def __init__(self, agent, config):
        self.agent = agent
        self.config = config
        self.current_input = None
        self.pending_interrupt = None
        self.output_buffer = []

    def start(self, query: str) -> Generator[str, None, None]:
        """Start streaming the agent response."""
        self.current_input = {"messages": [HumanMessage(content=query)]}
        self.output_buffer = []
        self.pending_interrupt = None

        return self._stream()

    def resume(self, decisions: list) -> Generator[str, None, None]:
        """Resume after interrupt with user decisions."""
        self.current_input = Command(resume={"decisions": decisions})
        return self._stream()

    def _stream(self) -> Generator[str, None, None]:
        """Internal streaming method."""
        stream = self.agent.stream(
            self.current_input,
            config=self.config,
            stream_mode="values",
        )

        for chunk in stream:
            # Handle interrupt
            if "__interrupt__" in chunk:
                interrupt_tuple = chunk["__interrupt__"]
                interrupt_obj = interrupt_tuple[0]
                value = interrupt_obj.value

                action_requests = value.get("action_requests", [])

                # Store pending interrupt
                self.pending_interrupt = action_requests

                # Yield interrupt marker
                yield json.dumps({"type": "interrupt", "actions": action_requests})
                return

            # Handle normal output
            latest_message = (
                chunk.get("messages", [])[-1] if chunk.get("messages") else None
            )

            if latest_message and latest_message.content:
                if isinstance(latest_message, AIMessage):
                    content = latest_message.content
                    self.output_buffer.append(content)
                    yield json.dumps({"type": "content", "content": content})

            elif latest_message and getattr(latest_message, "tool_calls", None):
                tool_names = [tc["name"] for tc in latest_message.tool_calls]
                yield json.dumps({"type": "tools", "tools": tool_names})

        # Stream complete
        yield json.dumps({"type": "complete"})


# ============================================================
# SESSION STATE MANAGEMENT
# ============================================================
def init_session_state():
    """Initialize Streamlit session state variables."""
    defaults = {
        "chat_history": [],
        "agent": None,
        "stream_handler": None,
        "pending_interrupt": None,
        "current_output": "",
        "is_streaming": False,
        "interrupt_index": 0,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    # Initialize agent if not already done
    if st.session_state.agent is None:
        agent, conn = create_research_agent()
        st.session_state.agent = agent
        st.session_state.db_conn = conn
        st.session_state.stream_handler = AgentStreamHandler(agent, get_agent_config())


# ============================================================
# UI COMPONENTS
# ============================================================
def render_sidebar():
    """Render the sidebar with system information."""
    with st.sidebar:
        st.title("🔬 Research AI Agent")
        st.markdown("---")

        st.subheader("System Status")
        if st.session_state.is_streaming:
            status = "⏳ Processing..."
        elif st.session_state.pending_interrupt:
            status = "🛑 Awaiting Approval"
        else:
            status = "✅ Ready"

        st.markdown(f"**Status:** {status}")

        st.markdown("---")
        st.subheader("Tools")

        st.markdown("""
        **Requires Approval:**
        - 🌐 `web_search` - Web search
        - 📄 `arxiv` - Academic papers

        **Auto-Approved:**
        - 📖 `wikipedia` - Encyclopedia
        - ⏰ `get_current_datetime` - Date/Time
        """)

        st.markdown("---")
        st.subheader("Session")
        st.markdown(f"**Thread ID:** `{THREAD_ID}`")

        if st.button("Clear Chat History", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()


def render_chat_message(role: str, content: str):
    """Render a single chat message."""
    with st.chat_message(role):
        st.markdown(content)


def render_interrupt_ui():
    """Render the interrupt approval UI."""
    if not st.session_state.pending_interrupt:
        return False

    interrupts = st.session_state.pending_interrupt

    # Get current interrupt index
    idx = st.session_state.get("interrupt_index", 0)

    if idx >= len(interrupts):
        # All interrupts processed
        st.session_state.pending_interrupt = None
        st.session_state.interrupt_index = 0
        return False

    action = interrupts[idx]
    tool_name = action.get("name", "unknown")
    tool_args = action.get("args", {})

    st.markdown("---")
    st.subheader("🛑 Tool Approval Required")

    # Tool info in expander
    with st.expander("View Tool Details", expanded=True):
        st.markdown(f"**Tool Name:** `{tool_name}`")
        st.markdown("**Arguments:**")
        st.json(tool_args)

    # Create columns for buttons
    col1, col2, col3 = st.columns(3)

    # Handle the decision
    decision = st.session_state.get(f"decision_{idx}")

    with col1:
        if st.button("✅ Approve", use_container_width=True, key=f"approve_{idx}"):
            decision = {"type": "approve", "args": tool_args}
            st.session_state[f"decision_{idx}"] = decision
            st.rerun()

    with col2:
        # Edit button - show text area
        edit_key = f"edit_mode_{idx}"
        edit_mode = st.session_state.get(edit_key, False)

        if st.button("✏️ Edit", use_container_width=True, key=f"edit_{idx}"):
            st.session_state[edit_key] = True
            st.rerun()

    with col3:
        if st.button("❌ Reject", use_container_width=True, key=f"reject_{idx}"):
            decision = {
                "type": "reject",
                "args": tool_args,
                "reason": "Rejected by user",
            }
            st.session_state[f"decision_{idx}"] = decision
            st.rerun()

    # Edit mode UI
    if st.session_state.get(edit_key, False):
        st.markdown("**Edit Arguments (JSON):**")
        default_json = json.dumps(tool_args, indent=2)
        edited_json = st.text_area(
            "Modified Arguments",
            value=default_json,
            height=200,
            key=f"json_editor_{idx}",
        )

        col_save, col_cancel = st.columns(2)

        with col_save:
            if st.button(
                "💾 Save & Approve", use_container_width=True, key=f"save_{idx}"
            ):
                try:
                    new_args = json.loads(edited_json)
                    decision = {"action": "approve", "args": new_args}
                    st.session_state[f"decision_{idx}"] = decision
                    st.session_state[edit_key] = False
                    st.rerun()
                except json.JSONDecodeError as e:
                    st.error(f"Invalid JSON: {e}")

        with col_cancel:
            if st.button("Cancel", use_container_width=True, key=f"cancel_{idx}"):
                st.session_state[edit_key] = False
                st.rerun()

    # Process decision if made
    if decision:
        # Collect all decisions so far
        decisions = []
        for i in range(idx + 1):
            d = st.session_state.get(f"decision_{i}")
            if d:
                decisions.append(d)

        # Continue with all decisions
        st.session_state.pending_interrupt = None
        st.session_state.interrupt_index = 0
        st.session_state.is_streaming = True
        st.session_state.current_output = ""

        # Resume agent execution with UI streaming
        handler = st.session_state.stream_handler

        with st.chat_message("assistant"):
            status = st.status("🔄 Resuming agent...", expanded=True)
            output_placeholder = st.empty()

            for output in handler.resume(decisions):
                try:
                    data = json.loads(output)
                    if data["type"] == "content":
                        st.session_state.current_output += data["content"]
                        output_placeholder.markdown(
                            st.session_state.current_output + " ▌"
                        )
                    elif data["type"] == "tools":
                        for tool in data["tools"]:
                            status.write(f"⚙️ Executing tool: `{tool}`...")
                    elif data["type"] == "interrupt":
                        st.session_state.pending_interrupt = data["actions"]
                        status.update(
                            label="🛑 Waiting for user approval", state="error"
                        )
                        break
                    elif data["type"] == "complete":
                        status.update(
                            label="✅ Run complete", state="complete", expanded=False
                        )
                except json.JSONDecodeError:
                    st.session_state.current_output += output
                    output_placeholder.markdown(st.session_state.current_output + " ▌")

            output_placeholder.markdown(st.session_state.current_output)
            st.session_state.is_streaming = False

            if (
                not st.session_state.pending_interrupt
                and st.session_state.current_output
            ):
                st.session_state.chat_history.append(
                    {"role": "assistant", "content": st.session_state.current_output}
                )
                st.session_state.current_output = ""

        st.rerun()

    return True


def process_stream_output(output: str):
    """Process streaming output from the agent."""
    try:
        data = json.loads(output)

        if data["type"] == "interrupt":
            st.session_state.pending_interrupt = data["actions"]
            st.session_state.interrupt_index = 0

        elif data["type"] == "content":
            st.session_state.current_output += data["content"]

        elif data["type"] == "tools":
            # Tool call info - could be stored for display
            pass

    except json.JSONDecodeError:
        # Raw content
        st.session_state.current_output += output


def handle_user_query(query: str):
    """Handle a new user query with real-time UI streaming."""
    # Add user message to history
    st.session_state.chat_history.append({"role": "user", "content": query})

    with st.chat_message("assistant"):
        # 1. Create a status container for tool tracking
        status = st.status("🧠 Agent is thinking...", expanded=True)
        # 2. Create an empty container for real-time text streaming
        output_placeholder = st.empty()

        st.session_state.is_streaming = True
        st.session_state.current_output = ""
        st.session_state.pending_interrupt = None
        st.session_state.interrupt_index = 0

        handler = st.session_state.stream_handler

        # Clear previous decisions
        for key in list(st.session_state.keys()):
            if key.startswith("decision_"):
                del st.session_state[key]

        # 3. Stream the output and update the UI live
        for output in handler.start(query):
            try:
                data = json.loads(output)

                if data["type"] == "content":
                    st.session_state.current_output += data["content"]
                    # Add a blinking cursor effect while typing
                    output_placeholder.markdown(st.session_state.current_output + " ▌")

                elif data["type"] == "tools":
                    for tool in data["tools"]:
                        status.write(f"⚙️ Calling tool: `{tool}`...")

                elif data["type"] == "interrupt":
                    st.session_state.pending_interrupt = data["actions"]
                    status.update(label="🛑 Waiting for user approval", state="error")
                    break  # Stop loop to wait for UI decision

                elif data["type"] == "complete":
                    status.update(
                        label="✅ Run complete", state="complete", expanded=False
                    )

            except json.JSONDecodeError:
                st.session_state.current_output += output
                output_placeholder.markdown(st.session_state.current_output + " ▌")

        # Clean up cursor and state
        output_placeholder.markdown(st.session_state.current_output)
        st.session_state.is_streaming = False

        # If no interrupt is pending, save the final response to chat history
        if not st.session_state.pending_interrupt and st.session_state.current_output:
            st.session_state.chat_history.append(
                {"role": "assistant", "content": st.session_state.current_output}
            )
            st.session_state.current_output = ""


# ============================================================
# MAIN APPLICATION
# ============================================================
def main():
    """Main application entry point."""
    st.set_page_config(
        page_title="Research AI Agent",
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Initialize session state
    init_session_state()

    # Render sidebar
    render_sidebar()

    # Main title
    st.title("🔬 Research AI Agent")
    st.markdown("Human-in-the-Loop enabled - Approve, Edit, or Reject tool calls")

    # Render chat history
    for msg in st.session_state.chat_history:
        render_chat_message(msg["role"], msg["content"])

    # Render current output if streaming
    if st.session_state.current_output:
        render_chat_message("assistant", st.session_state.current_output)

    # Handle interrupt UI
    if render_interrupt_ui():
        return

    # Chat input
    if prompt := st.chat_input("Ask me anything..."):
        handle_user_query(prompt)
        st.rerun()


if __name__ == "__main__":
    main()
