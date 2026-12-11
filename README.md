# LangGraph Agent Chatbot

A chatbot built on **LangGraph** + **Gemini**, with a Streamlit UI. Type or talk to it.

## Features

- **Voice assistant**: tap the mic in the chat box. Gemini transcribes speech, the agent answers, and the reply is
  spoken back with Groq's Orpheus TTS (falls back to edge-tts, then the browser's built-in speech). Works for confirmations too: say "yes" or "no".
- **Tool-calling agent**: weather (Open-Meteo), calculator, Google Search grounding
- **PDF Q&A (RAG)**: upload a PDF per chat, indexed with FAISS + Gemini embeddings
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

Voice wraps the graph, so every tool, RAG and human-in-the-loop flow works by voice as well:

```
🎙️ mic → Gemini speech-to-text → LangGraph agent → Groq Orpheus TTS → 🔊
```

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add your GOOGLE_API_KEY
streamlit run chatbot_frontend.py
```

The filesystem MCP server needs Node.js (`npx`). Any MCP server whose command is missing is skipped.

Or with Docker:

```bash
docker build -t llm-chatbot .
docker run -p 7860:7860 -e GOOGLE_API_KEY=... llm-chatbot
```

## Deploy (Streamlit Community Cloud, free)

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub → **Create app** → *Deploy a public app from GitHub*.
2. Repository `vedu-alive/llm-chatbot`, branch `main`, main file `chatbot_frontend.py`.
3. **Advanced settings** → Python **3.12**, and paste into **Secrets**:
   ```toml
   GOOGLE_API_KEY = "your-key"
   GROQ_API_KEY = "your-groq-key"
   DEMO_MODE = "true"
   MAX_MESSAGES_PER_SESSION = "25"
   ```
4. **Deploy**. `packages.txt` installs Node.js for the filesystem MCP server.

`DEMO_MODE` gives each visitor only their own conversations and caps messages per session.
Chat history is stored in SQLite on the app's disk, so it resets when the app restarts or redeploys.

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
| `EMBEDDING_MODEL` | `models/gemini-embedding-001` | Embeddings for PDF search |
| `STT_MODEL` | `GEMINI_MODEL` | Gemini model used to transcribe speech |
| `GROQ_API_KEY` | (none) | Enables Groq Orpheus text-to-speech (free key at console.groq.com) |
| `GROQ_TTS_VOICE` | `hannah` | `autumn`, `diana`, `hannah`, `austin`, `daniel`, `troy` |
| `TTS_VOICE` | `en-US-AvaMultilingualNeural` | edge-tts fallback voice (`edge-tts --list-voices`) |
| `MAX_SPOKEN_CHARS` | `1000` | Longer replies are trimmed when read aloud |
