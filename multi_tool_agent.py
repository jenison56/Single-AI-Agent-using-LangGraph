import os
import requests
import operator
import logging
from datetime import datetime
from dotenv import load_dotenv
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.messages import SystemMessage, ToolMessage, HumanMessage, AnyMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from typing_extensions import TypedDict, Annotated
from typing import Literal

# LOGGER SETUP
logging.basicConfig(
    filename="tool_usage.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
console = logging.getLogger()
console.addHandler(logging.StreamHandler())

def log_tool_usage(tool_name: str, args: dict):
    """Log tool usage."""
    log_entry = f"Tool used: {tool_name} | Args: {args}"
    logging.info(log_entry)
    print(f"[LOGGER] {log_entry}")


# ENV SETUP
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.1,
    max_retries=2,
    google_api_key=api_key,
)

# TOOLS
@tool
def calculate(expression: str) -> str:
    """
    Perform arithmetic operations from an expression string.
    Example:
      '12 * 3' or '(25 + 10) / 5'
    """
    try:
        result = eval(expression, {"__builtins__": {}})
        return f"Result of '{expression}' = {result}"
    except Exception as e:
        return f"Error evaluating expression: {e}"


@tool
def get_weather(city: str) -> str:
    """Fetch current weather for a city using OpenWeather API."""
    api_key = os.getenv("OPENWEATHER_API_KEY")
    if not api_key:
        return "Missing OpenWeather API key. Please set OPENWEATHER_API_KEY in .env."

    try:
        url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"
        res = requests.get(url)
        data = res.json()

        if res.status_code != 200 or "main" not in data:
            return f"Could not find weather data for '{city}'. Reason: {data.get('message', 'Unknown error')}"

        temp = data["main"]["temp"]
        desc = data["weather"][0]["description"].capitalize()
        humidity = data["main"]["humidity"]
        wind = data["wind"]["speed"]

        return (
            f"Weather in {city}:\n"
            f"Temperature: {temp}°C\n"
            f"Condition: {desc}\n"
            f"Humidity: {humidity}%\n"
            f"Wind Speed: {wind} m/s"
        )
    except Exception as e:
        return f"Error fetching weather: {e}"


@tool
def google_search(query: str, num_results: int = 3) -> str:
    """Perform a Google search using SerpAPI and return top results."""
    serp_api_key = os.getenv("SERPAPI_API_KEY")
    if not serp_api_key:
        return "Missing SerpAPI key. Set SERPAPI_API_KEY in .env."

    try:
        url = "https://serpapi.com/search"
        params = {"q": query, "num": num_results, "api_key": serp_api_key}
        res = requests.get(url, params=params)
        data = res.json()
        if "organic_results" not in data:
            return "No search results found."
        results = data["organic_results"][:num_results]
        formatted = "\n".join(
            [f"{i+1}. {r.get('title')} - {r.get('link')}" for i, r in enumerate(results)]
        )
        return f"Top {num_results} results for '{query}':\n{formatted}"
    except Exception as e:
        return f"Error performing search: {e}"


# TOOL SETUP
tools = [calculate, get_weather, google_search]
tools_by_name = {tool.name: tool for tool in tools}
model_with_tools = model.bind_tools(tools)


# GRAPH STATE
class MessagesState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    llm_calls: int


def llm_call(state: dict):
    """Main LLM step."""
    return {
        "messages": [
            model_with_tools.invoke(
                [SystemMessage(
                    content="You are a helpful AI assistant that can calculate, check weather, and search the web."
                )] + state["messages"]
            )
        ],
        "llm_calls": state.get('llm_calls', 0) + 1,
    }


def tool_node(state: dict):
    """Perform the tool call."""
    result = []
    for tool_call in state["messages"][-1].tool_calls:
        tool_name = tool_call["name"]
        args = tool_call["args"]
        log_tool_usage(tool_name, args)
        tool = tools_by_name[tool_name]
        observation = tool.invoke(args)
        result.append(ToolMessage(content=observation, tool_call_id=tool_call["id"]))
    return {"messages": result}


def should_continue(state: MessagesState) -> Literal["tool_node", END]:
    """Decide if next step should call a tool or finish."""
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tool_node"
    return END


# MEMORY CHECKPOINTER (In-Memory)
checkpointer = MemorySaver()


# BUILD GRAPH
agent_builder = StateGraph(MessagesState)
agent_builder.add_node("llm_call", llm_call)
agent_builder.add_node("tool_node", tool_node)
agent_builder.add_edge(START, "llm_call")
agent_builder.add_conditional_edges("llm_call", should_continue, ["tool_node", END])
agent_builder.add_edge("tool_node", "llm_call")

# Compile agent with in-memory checkpoint
agent = agent_builder.compile(checkpointer=checkpointer)


# VISUALIZE GRAPH AS PNG
try:
    from IPython.display import Image, display
    
    # Generate PNG
    png_data = agent.get_graph().draw_mermaid_png()
    
    # Save to file
    with open("agent_graph.png", "wb") as f:
        f.write(png_data)
    

    
except Exception as e:
    print(f" Could not generate PNG: {e}")
    print(" Make sure you have 'pygraphviz' or 'graphviz' installed:")
    print("   pip install pygraphviz")
    print("   or: brew install graphviz (macOS) / apt install graphviz (Linux)\n")


# RUN INTERACTIVELY
print("\n🤖 AI Agent ready! Type 'exit' to quit.\n")

thread_id = "jenison-session"

while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        print("👋 Goodbye!")
        break

    messages = [HumanMessage(content=user_input)]

    result = agent.invoke(
        {"messages": messages},
        config={"configurable": {"thread_id": thread_id}}
    )

    for m in result["messages"]:
        m.pretty_print()