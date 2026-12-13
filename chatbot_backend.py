from langgraph.graph import StateGraph, START, END
import requests
import tempfile
from typing import TypedDict, Annotated, Dict, Any, Optional
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, RemoveMessage, AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langgraph.graph.message import add_messages, REMOVE_ALL_MESSAGES
from langgraph.types import interrupt
import asyncio
# from langgraph.checkpoint.memory import MemorySaver
#* Persistent
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langchain_mcp_adapters.client import MultiServerMCPClient
import aiosqlite
import threading
import shutil
import sys
from pathlib import Path

#*Tools
from langchain_core.tools import tool, BaseTool
from langchain_core.runnables import RunnableConfig
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_core.messages import (
    BaseMessage,
)
import image_gen
import owner_mail
import guardrails
from dotenv import load_dotenv
import os
load_dotenv()

_THREAD_RETRIEVERS: Dict[str, Any] = {}
_THREAD_METADATA: Dict[str, Any] = {}

def _get_retriever(thread_id: Optional[str]):
    """Fetch the retriever for a thread if available"""
    if thread_id and thread_id in _THREAD_RETRIEVERS:
        return _THREAD_RETRIEVERS[thread_id]
    return None


def ingest_pdf(file_bytes: bytes, thread_id: str, filename: Optional[str] = None) -> dict:
    """
    Build a FAISS retriever for the uploaded PDF and store it for the thread.

    Returns a summary that can be surfaced in the UI.
    """
    if not file_bytes:
        raise ValueError("No bytes received for ingestion")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tempFile:
        tempFile.write(file_bytes)
        tempPath = tempFile.name

    try:
        # ****************** RAG *******************************

        #* Load document
        loader = PyPDFLoader(tempPath)
        docs = loader.load()

        #* Split document
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150
        )
        splits = splitter.split_documents(docs)

        if not splits:
            raise ValueError("No extractable text found in the PDF")

        #* Generate embeddings
        #* Gemini embeddings via API: no local torch model, so the app fits on small free hosts
        embeddings = GoogleGenerativeAIEmbeddings(
            model=os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001"),
            google_api_key=os.getenv("GOOGLE_API_KEY"),
        )

        #* Create vector store
        vectorStore = FAISS.from_documents(splits, embeddings)

        #* Create retriever
        retriever = vectorStore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}
        )

        _THREAD_RETRIEVERS[str(thread_id)] = retriever

        _THREAD_METADATA[str(thread_id)] = {
            "filename": filename or os.path.basename(tempPath),
            "documents": len(docs),
            "chunks": len(splits)
        }

        return _THREAD_METADATA[str(thread_id)]

    finally:
        try:
            os.remove(tempPath)
        except OSError:
            pass


#* async loop for BE Task
_ASYNC_LOOP = asyncio.new_event_loop()
_ASYNC_THREAD = threading.Thread(target=_ASYNC_LOOP.run_forever, daemon=True)
_ASYNC_THREAD.start()


def _submit_async(coro):
    return asyncio.run_coroutine_threadsafe(coro, _ASYNC_LOOP)

def run_async(coro):
    return _submit_async(coro).result()

def submit_async_task(coro):
    """Schedule a coroutine on the backend event loop"""
    return _submit_async(coro)

#* MCP client
#* Paths and commands come from the environment so the same code runs locally and in the container.
APP_DIR = Path(__file__).resolve().parent
MCP_SANDBOX_DIR = Path(os.getenv("MCP_SANDBOX_DIR", APP_DIR / "sandbox"))
MCP_SANDBOX_DIR.mkdir(parents=True, exist_ok=True)


def _stdio_server(binary: str, fallback_cmd: str, fallback_args: list[str], extra_args: list[str] | None = None):
    """Prefer a pre-installed server binary, else run it through uvx/npx; skip it if neither exists."""
    extra_args = extra_args or []
    #* Also look next to the running Python: pip-installed servers land there even if it isn't on PATH
    local_bin = Path(sys.executable).parent / binary
    if local_bin.exists():
        return {"transport": "stdio", "command": str(local_bin), "args": extra_args}
    if shutil.which(binary):
        return {"transport": "stdio", "command": binary, "args": extra_args}
    if shutil.which(fallback_cmd):
        return {"transport": "stdio", "command": fallback_cmd, "args": [*fallback_args, *extra_args]}
    print(f"[MCP] skipping '{binary}': neither it nor '{fallback_cmd}' is installed")
    return None


_mcp_servers = {
    "deepwiki": {
        "transport": "streamable_http",
        "url": "https://mcp.deepwiki.com/mcp",
    },
    "fetch": _stdio_server("mcp-server-fetch", "uvx", ["mcp-server-fetch"]),
    "time": _stdio_server("mcp-server-time", "uvx", ["mcp-server-time"]),
    #* Off in the public demo: its folder would be shared by every visitor, so one visitor could plant
    #* files (and instructions) that another visitor's agent reads
    "filesystem": None if guardrails.DEMO_MODE else _stdio_server(
        "mcp-server-filesystem", "npx", ["-y", "@modelcontextprotocol/server-filesystem"],
        [str(MCP_SANDBOX_DIR)],
    ),
}
client = MultiServerMCPClient({name: cfg for name, cfg in _mcp_servers.items() if cfg})

#* RAG tool
@tool
def ragTool(query: str, config: RunnableConfig) -> dict:
    """
    Retrieve relevant information from the PDF document uploaded to this chat.
    Only pass the search query; the chat thread is resolved automatically.
    """
    thread_id = str((config or {}).get("configurable", {}).get("thread_id", ""))
    retriever = _get_retriever(thread_id)
    if retriever is None:
        return {
            "error": "no document index for this chat upload a PDF document first",
            "query": query
        }
    
    result = retriever.invoke(query)
    context = [doc.page_content for doc in result]
    metadata = [doc.metadata for doc in result]

    return {
        "query": query,
        "context": context,
        "metadata": metadata,
        "sourcefile": _THREAD_METADATA.get(str(thread_id), {}).get("filename")
    }

@tool 
def calculate(num1:float, num2:float, operator:str) -> dict:
    """
    Perform a basic arithmetic operations on two numbers.
    supported operators add, sub, mul, div
    """
    try:
        if operator == "add":
            result = num1 + num2
        elif operator == "sub":
            result = num1 - num2
        elif operator == "mul":
            result = num1 * num2
        elif operator == "div":
            if num2 == 0: 
                return {"error": "Division by zero is not allowed"} 
            result = num1/num2
        else:
            return {"error": f"Unsupported operator '{operator}'"}
        
        return {"num1": num1, "num2": num2, "operator": operator, "result": result}
    except Exception as e:
        return {"error": str(e)}

@tool
def get_weather_data(city: str) -> dict | str:
  """
  This function fetches the current weather data for a given city
  """
  # Open-Meteo: free, no API key. Step 1: geocode the city name.
  geo = requests.get(
    "https://geocoding-api.open-meteo.com/v1/search",
    params={"name": city, "count": 1},
    timeout=15,
  ).json()
  if not geo.get("results"):
    return f"Could not find a location named '{city}'"
  place = geo["results"][0]

  # Step 2: fetch current conditions for those coordinates.
  weather = requests.get(
    "https://api.open-meteo.com/v1/forecast",
    params={
      "latitude": place["latitude"],
      "longitude": place["longitude"],
      "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code",
    },
    timeout=15,
  ).json()
  return {"location": f"{place['name']}, {place.get('country', '')}", **weather["current"], "units": weather["current_units"]}

@tool
def bookMovieTicket(movie_name:str, no_of_tickers:int) -> dict:
    """
    Simulate the ticket booking of movie name, and the number of seats to be booked.
    HUMAN IN LOOP
    Before booking the ticket, this function call will interrupt and wait for human response 
    for movie name and number of seats
    """
    userInput= interrupt(f"booking {no_of_tickers} tickets for the movie {movie_name}? (yes/no)")
    
    if(isinstance(userInput, str) and userInput.lower() == "yes"):
        return {
            "status":"success",
            "message": f"{no_of_tickers} tickets are booked for the movie {movie_name}",
            "movie": movie_name,
            "No of Tickets": no_of_tickers
        }
    else: 
        return {
            "status":"rejected",
            "message": f"Booking tickets for the movie {movie_name} is declined",
            "movie": movie_name,
            "No of Tickets": no_of_tickers
        }

@tool
def generate_image(prompt: str, config: RunnableConfig) -> dict:
    """
    Generate an image from a text description, e.g. when the user asks to create, draw, design or
    generate a picture, illustration, logo or artwork.
    Pass a vivid, detailed prompt in English (subject, setting, style, lighting, colours).
    The image is shown to the user below your reply with a download button, so do not include links,
    markdown images or the image id in your answer; just briefly describe what you generated.
    """
    #* Guard 4: check the prompt against the content policy before generating. The image model has no
    #* safety filter of its own and the result is published by this app, so if the check can't run,
    #* we refuse (fail closed) rather than risk an unsafe image.
    verdict = guardrails.policy_check(prompt, purpose="image_prompt")
    if not verdict["allowed"]:
        if verdict["checked_by"] == "none":
            return {"status": "error", "error": "The image safety check is temporarily unavailable. Please try again in a minute."}
        return {"status": "error", "error": f"This image request was declined by the content policy ({verdict['category']}). Tell the user it can't be generated."}

    configurable = (config or {}).get("configurable", {})
    session_id = str(configurable.get("session_id") or configurable.get("thread_id", ""))
    limit_message = guardrails.image_quota.try_acquire(session_id)
    if limit_message:
        return {"status": "error", "error": limit_message}
    try:
        result = image_gen.generate(prompt)
        return {"status": "success", "image_id": result["image_id"], "prompt": prompt}
    except Exception as e:
        guardrails.image_quota.release(session_id)
        return {"status": "error", "error": f"Image generation failed: {e}"}

@tool
def send_email_to_owner(sender_name: str, sender_contact: str, message: str, config: RunnableConfig) -> dict:
    """
    Email a message from the user to Vedansh, the owner and creator of this app.
    Call this ONLY when the user wants to contact, reach, hire or message the owner.
    You need all three from the user's own messages: their name, a way to reply to them
    (email address or phone number) and the message. If any is missing, ask the user for it;
    never invent details. The email can only go to the owner. The app shows the user a preview
    and asks them to approve it before anything is sent, so don't ask for confirmation yourself.
    """
    #* 1. Fail fast: tell the user now if email isn't set up, the details are unusable, or they've hit
    #*    the limit, rather than after they've approved. (This part re-runs when the graph resumes
    #*    after the interrupt below; that's fine because it doesn't change anything.)
    if not owner_mail.is_configured():
        return {"status": "error", "error": "Emailing the owner isn't set up on this server yet. Suggest the user reach out on LinkedIn or GitHub instead."}
    problem = owner_mail.validate(sender_name, sender_contact, message)
    if problem:
        return {"status": "error", "error": problem}
    configurable = (config or {}).get("configurable", {})
    session_id = str(configurable.get("session_id") or configurable.get("thread_id", ""))
    limit_message = guardrails.email_quota.peek(session_id)
    if limit_message:
        return {"status": "error", "error": limit_message}

    #* 2. Human in the loop: pause the graph and show the exact email. Nothing is sent without "yes",
    #*    so a prompt injection can't make the agent send mail behind the user's back.
    answer = interrupt(owner_mail.approval_prompt(sender_name, sender_contact, message))
    if not owner_mail.is_approval(answer):
        guardrails.log_event("email_declined")
        return {"status": "cancelled", "message": "The user said no at the preview, so nothing was sent. Tell them it was not sent and offer to change the message."}

    #* 3. Reserve one email from the quota only now, and give it back if sending fails.
    limit_message = guardrails.email_quota.try_acquire(session_id)
    if limit_message:
        return {"status": "error", "error": limit_message}
    try:
        owner_mail.send(sender_name, sender_contact, message)
    except Exception as e:
        guardrails.email_quota.release(session_id)
        guardrails.log_event("email_failed", error=str(e)[:200])
        return {"status": "error", "error": "The email could not be sent right now. Ask the user to try again later."}
    guardrails.log_event("email_sent")
    return {"status": "success", "message": f"Email sent to {owner_mail.OWNER_NAME}. Briefly confirm it was sent and that {owner_mail.OWNER_NAME} will reply using the contact details the user gave."}

def loadMcpTool() -> list[BaseTool]:
    """Load tools server by server so one unreachable server doesn't drop the others."""
    tools: list[BaseTool] = []
    for name in client.connections:
        try:
            tools.extend(run_async(client.get_tools(server_name=name)))
        except BaseException as e:
            errs = getattr(e, "exceptions", [e])
            print(f"[MCP] failed to load '{name}' tools: {[str(x) for x in errs]}")
    return tools

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    summary: str
    #* Latest guard verdict (blocked or not, scores). Kept in state so it shows up in LangSmith traces
    #* and so the graph can route a blocked message straight to the end.
    guard: dict

# Configure according to the selected model's documented context limit.
CONTEXT_TOKEN_LIMIT = int(
    os.getenv("MODEL_CONTEXT_TOKEN_LIMIT", "32000")
)

SUMMARY_THRESHOLD = 0.75
RECENT_MESSAGE_COUNT = 10

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

model = ChatGoogleGenerativeAI(google_api_key=os.getenv("GOOGLE_API_KEY"), model=GEMINI_MODEL, temperature=0.7)
summaryModel = ChatGoogleGenerativeAI(
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    model=GEMINI_MODEL,
    temperature=0
)


#* Google Search tool: Gemini's built-in search grounding runs server-side.
#* Wrapped as a function tool via a separate model so it can coexist with other function tools.
searchModel = ChatGoogleGenerativeAI(google_api_key=os.getenv("GOOGLE_API_KEY"), model=GEMINI_MODEL, temperature=0).bind_tools([{"google_search": {}}])

@tool
def google_search(query: str) -> dict:
    """
    Search Google for up-to-date information (news, current events, recent facts).
    Use this when the answer may not be in the model's knowledge or in the PDF.
    """
    try:
        response = searchModel.invoke(f"Search the web and answer concisely with key facts: {query}")
        grounding = (response.response_metadata or {}).get("grounding_metadata", {}) or {}
        sources = [
            {"title": c.get("web", {}).get("title"), "url": c.get("web", {}).get("uri")}
            for c in grounding.get("grounding_chunks", [])
        ]
        return {"query": query, "answer": response.text, "sources": sources}
    except Exception as e:
        return {"error": str(e)}

clientTools = loadMcpTool()
agentTools = [get_weather_data, calculate, google_search, ragTool, bookMovieTicket, generate_image, send_email_to_owner, *clientTools]

#* Integrating tools to llm model
modelWithTools = model.bind_tools(agentTools) if agentTools else model

#* Nodes
# async def chat_node(state: ChatState) -> ChatState:
#     message = state.get("messages")
#     #* used LLM Model with tools
#     response = await modelWithTools.ainvoke(message)
#     return {"messages": [response]}

async def chat_node(state: ChatState) -> ChatState:

    messages = state.get("messages", [])
    summary = state.get("summary", "")

    system_message = SystemMessage(content=guardrails.system_prompt(summary))

    #* Cap tool-call rounds per message: once reached, the model must answer with what it has
    if guardrails.tool_rounds_this_turn(messages) >= guardrails.MAX_TOOL_ROUNDS_PER_TURN:
        history, results = guardrails.final_answer_messages(messages)
        response = await model.ainvoke([
            system_message,
            *history,
            SystemMessage(content=f"{guardrails.TOOL_LIMIT_NOTE}\n\nTool results gathered for this message:\n{results}"),
        ])
        #* Gemini may still emit tool calls here; drop them so the turn is guaranteed to end
        response = guardrails.without_tool_calls(response)
    else:
        response = await modelWithTools.ainvoke(
            [system_message, *messages]
        )

    return {"messages": [response]}

# async def prepareMessageSummary(state: ChatState) -> ChatState:
#     """
#     Prepare a summary of the chat messages to reduce context size.
#     This is a placeholder implementation; you may want to implement a more sophisticated summarization strategy.
#     """
#     messages = state.get("messages", [])
#     # For simplicity, we will just concatenate the last 5 messages into a summary
#     summary = " ".join([msg.text if hasattr(msg, "text") else str(msg.content) for msg in messages[-5:]])
#     return {"messages": [{"type": "summary", "content": summary}]}

# async def ReduceContext(state: ChatState):
#     """
#     Reduce the context of the chat state to fit within the model's token limit.
#     This is a placeholder implementation; you may want to implement a more sophisticated context reduction strategy.
#     """
#     messages = state.get("messages", [])
#     # For simplicity, we will just keep the last 5 messages
#     reduced_messages = messages[-5:]
#     return {"messages": reduced_messages}

async def countConversationTokens(messages, summary=""):
    """
    Count the number of tokens in the conversation, including the summary.
    This is a placeholder implementation; you may want to implement a more accurate token counting strategy.
    """
    conversation = f"""
    Existing summary:
    {summary}

    Conversation:
    {messages}
    """

    return model.get_num_tokens(conversation)

async def manage_context(state: ChatState) -> dict:
    messages = state.get("messages", [])
    previous_summary = state.get("summary", "")

    if not messages:
        return {}

    # Check current token usage
    token_count = await countConversationTokens(
        messages,
        previous_summary
    )

    threshold = int(
        CONTEXT_TOKEN_LIMIT * SUMMARY_THRESHOLD
    )

    # No summarization required
    if token_count < threshold:
        return {}

    print(
        f"Context limit approaching: "
        f"{token_count}/{CONTEXT_TOKEN_LIMIT}"
    )

    # Preserve the latest messages
    recent_start = max(
        0,
        len(messages) - RECENT_MESSAGE_COUNT
    )

    # Keep recent context starting at a user-message boundary
    while (
        recent_start < len(messages)
        and not isinstance(messages[recent_start], HumanMessage)
    ):
        recent_start += 1

    # Nothing safe to move into the summary
    if recent_start == 0 or recent_start >= len(messages):
        return {}

    old_messages = messages[:recent_start]
    recent_messages = messages[recent_start:]

    # Generate a rolling summary
    summary_response = await summaryModel.ainvoke([
        SystemMessage(content="""
        You are a conversation summarization assistant.

        Summarize the conversation while preserving:

        1. Important user requirements and preferences.
        2. Technical decisions and implementation details.
        3. Important facts, names and configurations.
        4. Unresolved issues and pending tasks.
        5. Important tool results and their outcomes.

        Remove repetitive information and unnecessary details.

        The summary will be used as context for future conversations.
        Do not invent information.
        """),

        HumanMessage(content=f"""
        Previous summary:
        {previous_summary or "No previous summary."}

        Older conversation messages:
        {old_messages}

        Create an updated consolidated summary.
        """)
    ])

    updated_summary = summary_response.content if isinstance(summary_response.content, str) else str(summary_response.content)

    print("Conversation summarized successfully.")

    #* Remove older messages from the checkpoint state
    #* while retaining the latest messages.
    return {
        "summary": updated_summary,
        "messages": [
            RemoveMessage(id=REMOVE_ALL_MESSAGES),
            *recent_messages
        ]
    }

#* Tools node
#* Every tool call goes through guardrails.(a)wrap_tool_call, which: asks the user before tools that change
#* files (guard 5), scans untrusted output for prompt injection (guard 3) and wraps it in <untrusted_content>
#* tags (guard 2). A hook on the ToolNode covers MCP tools too, which we can't edit.
toolNode = ToolNode(agentTools, wrap_tool_call=guardrails.wrap_tool_call, awrap_tool_call=guardrails.awrap_tool_call)


# checkpointer = MemorySaver()
# checkpointer = SqliteSaver(conn=conn)
graph = StateGraph(ChatState)

#* Flow of one turn:
#*   START -> input_guard --(blocked)--> END
#*                        --(allowed)--> manage_context -> chat_node <-> tools
#*                                                          chat_node --(final answer)--> output_guard -> END
#* input_guard screens the user's message before the model sees it; output_guard removes leaked
#* credentials from the final answer before it is saved (see guardrails.py for why each exists).

# Nodes
graph.add_node("input_guard", guardrails.input_guard)
graph.add_node("manage_context", manage_context)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", toolNode)
graph.add_node("output_guard", guardrails.output_guard)

# Edges
graph.add_edge(START, "input_guard")
graph.add_conditional_edges(
    "input_guard",
    guardrails.route_after_input_guard,
    {"allowed": "manage_context", "blocked": END},
)
graph.add_edge("manage_context", "chat_node")

#* tools_condition returns "tools" when the reply has tool calls, else END; send END to output_guard instead
graph.add_conditional_edges(
    "chat_node",
    tools_condition,
    {"tools": "tools", END: "output_guard"},
)

graph.add_edge("tools", "chat_node")
graph.add_edge("output_guard", END)

async def _init_checkpointer():
    db_path = Path(os.getenv("CHECKPOINT_DB_PATH", "chatbot.db"))
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = await aiosqlite.connect(database=str(db_path), check_same_thread=False)
    return AsyncSqliteSaver(conn)

# Checkpointer
checkpointer = run_async(_init_checkpointer())

chatbot = graph.compile(checkpointer=checkpointer)



async def _getChatHistory():
    all_checkpoints = {}

    async for checkpoint in checkpointer.alist(None):
        thread_id = checkpoint.config["configurable"]["thread_id"]

        if thread_id not in all_checkpoints:
            messages = checkpoint.checkpoint["channel_values"].get("messages", [])

            visible_messages = [
                m for m in messages
                if isinstance(m, (HumanMessage, AIMessage))
                and not isinstance(m, SystemMessage)
            ]

            if visible_messages:
                first_message = visible_messages[0]
                content = first_message.content

                all_checkpoints[thread_id] = {
                    "thread_id": thread_id,
                    "msg": content if isinstance(content, str) else str(content)
                }

    return list(all_checkpoints.values())

def _retrieveChatHistory():
    return run_async(_getChatHistory())

async def _getConversation(thread_id):
    state = await chatbot.aget_state(config={"configurable": {"thread_id": thread_id}})
    return state.values.get("messages", [])

def _retrieveConversation(thread_id):
    return run_async(_getConversation(thread_id))

async def _getPendingInterrupt(thread_id):
    state = await chatbot.aget_state(config={"configurable": {"thread_id": thread_id}})
    for task in state.tasks:
        for itr in task.interrupts:
            return itr.value
    return None

def get_pending_interrupt(thread_id):
    """Return the prompt of an unresolved interrupt for this thread, or None"""
    return run_async(_getPendingInterrupt(thread_id))

def thread_has_document(thread_id: str) -> bool:
    return str(thread_id) in _THREAD_RETRIEVERS

def thread_document_metadata(thread_id: str) -> dict:
    return _THREAD_METADATA.get(str(thread_id), {})

def deleteConversation(thread_id: str) -> None:
    """Delete all checkpoints for a thread and drop its in-memory PDF index"""
    run_async(checkpointer.adelete_thread(str(thread_id)))
    _THREAD_RETRIEVERS.pop(str(thread_id), None)
    _THREAD_METADATA.pop(str(thread_id), None)
