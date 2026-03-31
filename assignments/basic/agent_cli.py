import os
from dotenv import load_dotenv

from langchain_core.messages import HumanMessage, AIMessage
from langchain.agents import create_agent
from datetime import datetime


# Load variables from the .env file into the environment
load_dotenv()

# Read configuration with sensible defaults
MODEL_NAME = os.getenv("MODEL_NAME", "minimax-m2.5")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.7"))
MAX_TURNS = int(os.getenv("MAX_TURNS", "5"))

# LLM
# llm = ChatOllama(model=MODEL_NAME, temperature=TEMPERATURE)


# Tool(s)
def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"


def get_time(city: str) -> str:
    """Returns Current Time for a given city"""
    current_time = datetime.now().strftime("%H:%M:%S:%p")
    return f"It is {current_time} in {city}"


# Agent
agent = create_agent(
    model=f"ollama:{MODEL_NAME}",
    tools=[get_weather, get_time],
    system_prompt="You are a helpful assistant. Use the available tools when needed.",
)


chat_history = []


def trace():
    # Stream the agent execution to see each step as it happens
    for chunk in agent.stream(
        {
            "messages": [
                {"role": "user", "content": "What is the weather in Faisalabad?"}
            ]
        },
        stream_mode="updates",
    ):
        # Each chunk is a dict with the node name as key
        for node_name, node_output in chunk.items():
            print(f"--- Node: {node_name} ---")
        if "messages" in node_output:
            for msg in node_output["messages"]:
                role = msg.__class__.__name__
                content = getattr(msg, "content", "")
                tool_calls = getattr(msg, "tool_calls", None)
                if tool_calls:
                    for tc in tool_calls:
                        print(f"  Tool Call: {tc['name']}({tc['args']})")
                if content:
                    print(f"  [{role}]: {content[:300]}")
    print()


def chat(question: str) -> str:
    current_turns = len(chat_history) // 2
    if current_turns >= MAX_TURNS:
        return "Context window is full! Please type 'clear' to start a new chat."

    try:
        # Build messages list with history + new question
        messages = chat_history + [HumanMessage(content=question)]
        response = agent.invoke({"messages": messages})
        # Extract the last AI message
        answer = response["messages"][-1].content

    except Exception as e:
        return f"Error: {e}"

    chat_history.append(HumanMessage(content=question))
    chat_history.append(AIMessage(content=answer))

    remaining = MAX_TURNS - (current_turns + 1)
    if remaining <= 2:
        answer += f"\n\nWarning: Only {remaining} turn(s) left."

    return answer


if __name__ == "__main__":
    print("AI Agent! (type 'quit' to exit, 'clear' to reset)\n")
    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() == "quit":
            break
        if user_input.lower() == "clear":
            chat_history.clear()
            print("Memory cleared!\n")
            continue
        print(f"AI: {chat(user_input)}\n")
