# LangGraph Agent Chatbot

A chatbot built on **LangGraph** + **Gemini**, with a Streamlit UI. Type or talk to it.

## Features

- **Voice assistant**: tap the mic in the chat box. Gemini transcribes speech, the agent answers, and the reply is
  spoken back with Groq's Orpheus TTS (falls back to edge-tts, then the browser's built-in speech). Works for confirmations too: say "yes" or "no".
- **Image generation**: ask for a picture and the agent calls a `generate_image` tool (FLUX.1 [schnell] on
  Cloudflare Workers AI); the image is previewed in the chat with a download button
- **Tool-calling agent**: weather (Open-Meteo), calculator, Google Search grounding
- **PDF Q&A (RAG)**: upload a PDF per chat, indexed with FAISS + Gemini embeddings
- **MCP tools**: DeepWiki, fetch, time and a sandboxed filesystem via `langchain-mcp-adapters`
- **Human-in-the-loop**: the movie-booking tool pauses the graph with `interrupt()` and resumes on yes/no
- **Persistent memory**: async SQLite checkpointer, multiple conversations, streaming responses
- **Context management**: rolling summary when the conversation nears the model's context limit

## Guardrails

- **Untrusted content is marked**: output from tools that read outside sources (PDF, web pages, search,
  DeepWiki, weather) is wrapped in `<untrusted_content>` tags, with look-alike tags inside it neutralised.
  The system prompt tells the model to treat it as data and never follow instructions found in it.
- **Hardened system prompt**: only the user's messages are instructions; actions (booking, images) only on the
  user's request; never reveal the prompt, keys or configuration.
- **Smaller attack surface in the public demo**: the filesystem MCP server is disabled (its folder would be
  shared by all visitors).
- **Limits**: at most `MAX_TOOL_ROUNDS_PER_TURN` tool rounds per message (then the model must answer), and in
  demo mode `MAX_IMAGES_PER_SESSION` images per session and `MAX_IMAGES_PER_DAY` per day.
- **Human-in-the-loop** confirmation before booking tickets.

Offline tests: `python -m pytest test_guardrails.py`.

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
   CLOUDFLARE_ACCOUNT_ID = "your-account-id"
   CLOUDFLARE_API_TOKEN = "your-workers-ai-token"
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
| `DEMO_MODE` | `false` | Per-session history, message and image caps, no filesystem MCP |
| `MAX_MESSAGES_PER_SESSION` | `25` | Cap used in demo mode |
| `CHECKPOINT_DB_PATH` | `chatbot.db` | SQLite checkpoint file |
| `MCP_SANDBOX_DIR` | `./sandbox` | Directory exposed to the filesystem MCP server |
| `EMBEDDING_MODEL` | `models/gemini-embedding-001` | Embeddings for PDF search |
| `STT_MODEL` | `GEMINI_MODEL` | Gemini model used to transcribe speech |
| `GROQ_API_KEY` | (none) | Enables Groq Orpheus text-to-speech (free key at console.groq.com) |
| `GROQ_TTS_VOICE` | `hannah` | `autumn`, `diana`, `hannah`, `austin`, `daniel`, `troy` |
| `TTS_VOICE` | `en-US-AvaMultilingualNeural` | edge-tts fallback voice (`edge-tts --list-voices`) |
| `MAX_SPOKEN_CHARS` | `1000` | Longer replies are trimmed when read aloud |
| `CLOUDFLARE_ACCOUNT_ID` / `CLOUDFLARE_API_TOKEN` | (none) | Image generation on Workers AI (free daily allowance). Without them, a keyless, rate-limited fallback is tried |
| `CLOUDFLARE_IMAGE_MODEL` | `@cf/black-forest-labs/flux-1-schnell` | Workers AI text-to-image model |
| `IMAGE_STEPS` | `4` | Diffusion steps (1–8); more is slower and uses more of the free allowance |
| `IMAGE_DIR` | `./data/images` | Where generated images are saved |
| `MAX_TOOL_ROUNDS_PER_TURN` | `5` | Tool-call rounds allowed per message |
| `MAX_IMAGES_PER_SESSION` | `5` | Images per visitor session (demo mode) |
| `MAX_IMAGES_PER_DAY` | `100` | Images per day across the app (demo mode) |
