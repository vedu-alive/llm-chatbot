---
title: LangGraph Agent Chatbot
emoji: 🤖
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
short_description: LangGraph agent with tools, PDF RAG, MCP and HITL
---

# LangGraph Agent Chatbot

A chatbot built on **LangGraph** + **Gemini**, with a Streamlit UI.

## Features

- **Tool-calling agent**: weather (Open-Meteo), calculator, Google Search grounding
- **PDF Q&A (RAG)**: upload a PDF per chat, indexed with FAISS + `all-MiniLM-L6-v2` embeddings
- **MCP tools**: DeepWiki, fetch, time and a sandboxed filesystem via `langchain-mcp-adapters`
- **Human-in-the-loop**: the movie-booking tool pauses the graph with `interrupt()` and resumes on yes/no
- **Persistent memory**: async SQLite checkpointer, multiple conversations, streaming responses
- **Context management**: rolling summary when the conversation nears the model's context limit

## Architecture

```
START → manage_context → chat_node ⇄ tools
                              ↓
                             END
```

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .env.example .env          # add your GOOGLE_API_KEY
streamlit run chatbot_frontend.py
```

The `fetch`/`time` MCP servers need [`uv`](https://docs.astral.sh/uv/) and the filesystem server needs Node.js.
Any server whose command is missing is skipped.

Or with Docker:

```bash
docker build -t llm-chatbot .
docker run -p 7860:7860 -e GOOGLE_API_KEY=... llm-chatbot
```

## Deploy (Hugging Face Spaces, free)

1. Create a Space at huggingface.co/new-space → SDK **Docker** → Blank template.
2. In the Space's **Settings → Variables and secrets**, add the secret `GOOGLE_API_KEY`
   (optionally `HF_TOKEN`, `LANGCHAIN_API_KEY`).
3. In this GitHub repo's **Settings → Secrets and variables → Actions**:
   - secret `HF_TOKEN`: a Hugging Face token with **write** access
   - variable `HF_SPACE`: `<hf-username>/<space-name>`
4. Push to `main` (or run the *Deploy to Hugging Face Space* workflow). The Space builds the Dockerfile.

The deployed app runs with `DEMO_MODE=true`: each visitor sees only their own conversations and is limited
to `MAX_MESSAGES_PER_SESSION` messages. Free Spaces have no persistent disk, so chat history resets when the Space restarts.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `GOOGLE_API_KEY` | (none) | Gemini API key (required) |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Chat model |
| `MODEL_CONTEXT_TOKEN_LIMIT` | `32000` | Summarise when 75% of this is used |
| `DEMO_MODE` | `false` | Per-session history + message cap |
| `MAX_MESSAGES_PER_SESSION` | `25` | Cap used in demo mode |
| `CHECKPOINT_DB_PATH` | `chatbot.db` | SQLite checkpoint file |
| `MCP_SANDBOX_DIR` | `./sandbox` | Directory exposed to the filesystem MCP server |
