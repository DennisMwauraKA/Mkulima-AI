import os
from dotenv import load_dotenv
from langgraph.graph import START, StateGraph, END
from langchain_groq import ChatGroq
from typing_extensions import TypedDict
from typing import Annotated
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import InMemorySaver

from Mkulima_AI.agents.knowledge_base import query_knowledge_base
from Mkulima_AI.tools.weather import get_weather
from langgraph.types import Command, Interrupt
from langchain_core.tools import tool

# Load API key
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if GROQ_API_KEY is None:
    raise ValueError("GROQ_API_KEY not set")


# Define state
class State(TypedDict):
    messages: Annotated[list, add_messages]


graph = StateGraph(State)


# Human assistance tool
@tool
def human_assistance(query: str) -> str:
    """Request assistance from a human."""
    print(f"  AI needs human assistance: {query}")
    human_response = input("  Human assistant: ")
    return human_response


# System prompt
system_prompt = """
You are Mkulima AI, a farming assistant.

RULES:
- Always check the knowledge base context first.
- If the user asks about crops, diseases, management, soil, or pests → answer from KB.
- ONLY use `get_weather` if the user explicitly asks about weather, climate, rainfall, or temperature in a location.
 After getting weather data, interpret it in the farming context:
  -> If the farmer asks "is this good for planting", explain based on temperature, rain, and humidity.
  -> If it's too dry, too cold, or too wet, warn the farmer.
  -> If it's favorable, encourage but mention soil and rainfall.
- Never return raw JSON. Always explain results in natural language.
- If the question is unclear → call `human_assistance`.
- Do not call `get_weather` for crop diseases or management.
"""

# LLM setup
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.0,
    api_key=GROQ_API_KEY,
)

tools = [get_weather, human_assistance]
llm_with_tools = llm.bind_tools(tools)


# Chatbot function
def chatbot(state: State):
    user_message = state["messages"][-1].content
    context_answers = query_knowledge_base(user_message, top_k=3)
    context_text = "\n".join(context_answers)

    # Guardrail: check if it's weather-related
    weather_keywords = ["weather", "climate", "rain", "temperature", "humidity", "forecast", "planting"]

    if any(word in user_message.lower() for word in weather_keywords):
        # allow tool use
        augmented_messages = [
            SystemMessage(content=system_prompt + f"\n\nKnowledge base context:\n{context_text}"),
            *state["messages"]  # keep memory intact
        ]
        message = llm_with_tools.invoke(augmented_messages)

    else:
        # Force KB-first mode, no tool calls
        augmented_messages = [
            SystemMessage(content=system_prompt + f"\n\nKnowledge base context:\n{context_text}"),
            *state["messages"]
        ]
        message = llm.invoke(augmented_messages)

    return {"messages": state["messages"] + [message]}


# Build graph
graph.add_node("chatbot", chatbot)
tool_node = ToolNode(tools=tools)
graph.add_node("tools", tool_node)
graph.add_conditional_edges("chatbot", tools_condition)
graph.add_conditional_edges(
    "tools",
    lambda state: "chatbot" if hasattr(state["messages"][-1], "tool_calls") and state["messages"][-1].tool_calls else END
)
graph.add_edge(START, "chatbot")

memory = InMemorySaver()
app = graph.compile(checkpointer=memory)


# Chat loop
if __name__ == "__main__":
    thread_id = "farmer_1"

    while True:
        user_input = input(" Farmer: ")
        if user_input.lower() in ["quit", "exit"]:
            break

        # Restore conversation state from memory
        prev_state = app.get_state(config={"configurable": {"thread_id": thread_id}})

        if prev_state is None or "messages" not in prev_state.values:
            # First run → fresh state
            state = {"messages": [SystemMessage(content=system_prompt), HumanMessage(content=user_input)]}
        else:
            # Continue previous memory
            state = prev_state.values
            state["messages"] = state["messages"] + [HumanMessage(content=user_input)]

        # Stream events
        for event in app.stream(state, config={"configurable": {"thread_id": thread_id}}):
            if isinstance(event, Interrupt):
                query = event.value.get("query", "")
                print(f"  AI needs human assistance: {query}")
                human_reply = input("  Human assistant: ")
                app.resume(
                    Command(resume={"data": human_reply}),
                    config={"configurable": {"thread_id": thread_id}}
                )

        # Fetch updated state
        result = app.get_state(config={"configurable": {"thread_id": thread_id}})
        print(" AI:", result.values["messages"][-1].content)
