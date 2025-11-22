import sqlite3
import uuid
import requests
import datetime
import json
from typing import List, Dict, Any, Optional, TypedDict, Annotated

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_google_genai import ChatGoogleGenerativeAI

GOOGLE_API_KEY = ""
OPENWEATHERMAP_API_KEY = ""
NEWSAPI_KEY = ""

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=GOOGLE_API_KEY
)

search_tool = DuckDuckGoSearchRun(region="us-en")

@tool
def get_weather(city: str) -> str:
    """
    Fetches current weather for the given city using OpenWeatherMap.

    Parameters
    ----------
    city : str
        City name, e.g. "Mumbai" or "New Delhi, IN".

    Returns
    -------
    str
        A short, human-readable summary of current weather and observation timestamp,
        or an error message if the request fails.
    """
    if not city or not isinstance(city, str):
        return "Invalid input. Please provide a city name (e.g. 'London' or 'Delhi, IN')."

    endpoint = "https://api.openweathermap.org/data/2.5/weather"
    params = {"q": city, "appid": OPENWEATHERMAP_API_KEY, "units": "metric"}

    try:
        resp = requests.get(endpoint, params=params, timeout=8)
        resp.raise_for_status()
        data = resp.json()

        name = data.get("name")
        sys = data.get("sys", {})
        country = sys.get("country")
        weather = data.get("weather", [{}])[0].get("description", "N/A")
        main = data.get("main", {})
        temp = main.get("temp")
        feels_like = main.get("feels_like")
        humidity = main.get("humidity")
        wind = data.get("wind", {}).get("speed")

        parts = []
        if name:
            parts.append(f"{name}{', ' + country if country else ''}:")
        if weather:
            parts.append(f"{weather.capitalize()}")
        if temp is not None:
            parts.append(f"Temp {temp}°C (feels like {feels_like}°C)")
        if humidity is not None:
            parts.append(f"Humidity {humidity}%")
        if wind is not None:
            parts.append(f"Wind {wind} m/s")

        timestamp = datetime.datetime.utcfromtimestamp(data.get("dt", 0)).strftime("%Y-%m-%d %H:%M:%S UTC")
        summary = " | ".join(parts) + f" | Observed at {timestamp}"
        return summary
    except requests.HTTPError as e:
        try:
            err = resp.json().get("message", "")
            return f"OpenWeatherMap API error: {err} (HTTP {resp.status_code})"
        except Exception:
            return f"OpenWeatherMap HTTP error: {str(e)}"
    except Exception as e:
        return f"Error fetching weather: {str(e)}"

def _format_article_plain(a: Dict[str, Any], index: int) -> str:
    title = a.get("title") or "No title"
    source = a.get("source", {}).get("name") or "Unknown source"
    published_at = a.get("publishedAt") or ""
    description = (a.get("description") or "").strip()
    url = a.get("url") or ""
    lines = [f"{index}. {title} ({source}) - {published_at}"]
    if description:
        lines.append(f"   {description}")
    if url:
        lines.append(f"   {url}")
    return "\n".join(lines)

@tool
def get_news(query: str, page_size: int = 5) -> str:
    """
    Retrieve recent news articles matching a query using NewsAPI.

    Parameters
    ----------
    query : str
        Search query (e.g. "India economy").
    page_size : int, optional
        Maximum number of articles to retrieve (1..20), by default 5.

    Returns
    -------
    str
        Plain-text numbered list of articles (title, source, publishedAt, description, url)
        or an error message if the API call fails.
    """
    if not isinstance(query, str) or not query.strip():
        return "Invalid input. Provide a non-empty query string (e.g. 'India economy')."

    endpoint = "https://newsapi.org/v2/everything"
    params = {
        "q": query,
        "apiKey": NEWSAPI_KEY,
        "pageSize": max(1, min(20, int(page_size))),
        "sortBy": "publishedAt",
        "language": "en"
    }

    try:
        resp = requests.get(endpoint, params=params, timeout=8)
        resp.raise_for_status()
        data = resp.json()

        if data.get("status") != "ok":
            msg = data.get("message") or "NewsAPI returned non-ok status"
            return f"NewsAPI error: {msg}"

        articles = data.get("articles", [])[: params["pageSize"]]
        if not articles:
            return f"No articles found for query: '{query}'"

        items: List[str] = []
        for i, art in enumerate(articles, start=1):
            items.append(_format_article_plain(art, i))

        return "\n\n".join(items)
    except requests.HTTPError as e:
        try:
            err = resp.json().get("message", "")
            return f"NewsAPI HTTP error: {err} (status {resp.status_code})"
        except Exception:
            return f"NewsAPI HTTP error: {str(e)}"
    except Exception as e:
        return f"Error fetching news: {str(e)}"

tools = [
    search_tool,
    get_weather,
    get_news
]
llm_with_tools = llm.bind_tools(tools)

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState):
    messages = state.get("messages", [])
    response = llm_with_tools.invoke(messages)
    if isinstance(response, str):
        ai_msg = AIMessage(content=response)
    else:
        ai_msg = response
    return {"messages": [ai_msg]}

tool_node = ToolNode(tools)

conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)
graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")
chatbot = graph.compile(checkpointer=checkpointer)

def retrieve_all_threads() -> List[str]:
    """
    Returns list of saved thread_id strings found in the sqlite checkpointer.
    """
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        try:
            cfg = checkpoint.config.get("configurable", {})
            thread_id = cfg.get("thread_id")
            if thread_id:
                all_threads.add(str(thread_id))
        except Exception:
            continue
    return list(all_threads)

def delete_thread(thread_id: str) -> bool:
    """
    Deletes all saved checkpoints associated with the provided thread_id.
    Returns True if at least one checkpoint was deleted, False otherwise.
    """
    deleted_any = False
    for checkpoint in list(checkpointer.list(None)):
        try:
            cfg = checkpoint.config.get("configurable", {})
            cp_thread_id = cfg.get("thread_id")
            if cp_thread_id and str(cp_thread_id) == str(thread_id):
                try:
                    if hasattr(checkpointer, "delete"):
                        checkpointer.delete(checkpoint.id)
                    elif hasattr(checkpointer, "remove"):
                        checkpointer.remove(checkpoint.id)
                    else:
                        conn.execute("DELETE FROM checkpoints WHERE id = ?", (checkpoint.id,))
                        conn.commit()
                    deleted_any = True
                except Exception:
                    try:
                        cur = conn.cursor()
                        cur.execute("SELECT rowid, id, config FROM checkpoints")
                        rows = cur.fetchall()
                        for row in rows:
                            rowid, cid, config_text = row[0], row[1], row[2]
                            try:
                                parsed = json.loads(config_text)
                            except Exception:
                                parsed = None
                            if parsed:
                                cfg2 = parsed.get("configurable", {})
                                if str(cfg2.get("thread_id")) == str(thread_id):
                                    cur.execute("DELETE FROM checkpoints WHERE rowid = ?", (rowid,))
                                    deleted_any = True
                        conn.commit()
                    except Exception:
                        pass
        except Exception:
            continue

    return deleted_any

__all__ = [
    "chatbot",
    "retrieve_all_threads",
    "delete_thread",
    "checkpointer",
    "conn",
]
