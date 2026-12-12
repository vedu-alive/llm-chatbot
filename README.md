# LangGraph Agent Chatbot

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://vedansh-llm-chatbot.streamlit.app/)

**Live demo: [vedansh-llm-chatbot.streamlit.app](https://vedansh-llm-chatbot.streamlit.app/)**

A chatbot built on **LangGraph** + **Gemini**, with a Streamlit UI. Type or talk to it.

> The demo runs on Streamlit's free tier and sleeps when idle. If you see a "wake up" button, click it and
> give it about 30 seconds.

## Features

- **Voice assistant**: tap the mic in the chat box. Gemini transcribes speech, the agent answers, and the reply is
  spoken back with Groq's Orpheus TTS (falls back to edge-tts, then the browser's built-in speech). Works for confirmations too: say "yes" or "no".
- **Image generation**: ask for a picture and the agent calls a `generate_image` tool (FLUX.1 [schnell] on
  Cloudflare Workers AI); the image is previewed in the chat with a download button
- **Tool-calling agent**: weather (Open-Meteo), calculator, Google Search grounding
- **PDF Q&A (RAG)**: attach a PDF with the 📎 button in the chat box; it's indexed with FAISS + Gemini embeddings
- **MCP tools**: DeepWiki, fetch, time and a sandboxed filesystem via `langchain-mcp-adapters`
- **Human-in-the-loop**: the movie-booking tool pauses the graph with `interrupt()` and resumes on yes/no
- **Persistent memory**: async SQLite checkpointer, multiple conversations, streaming responses
- **Context management**: rolling summary when the conversation nears the model's context limit

## Guardrails

Layered defences against prompt injection and misuse (details and reasoning in [`guardrails.py`](guardrails.py)):

| # | Guard | Stops | How |
|---|---|---|---|
| 1 | Smaller attack surface + limits | tool loops, quota abuse | filesystem MCP off in demo; max tool rounds per message; image caps per session/day |
| 2 | Hardened prompt + untrusted tags | model obeying text inside documents | tool output from outside sources wrapped in `<untrusted_content>`; look-alike tags escaped |
| 3 | Prompt-injection classifier | "ignore previous instructions" attacks | Llama Prompt Guard 2 (Groq) on every user message and on untrusted tool output |
| 4 | Content-policy classifier | harmful images | gpt-oss-safeguard (Groq), Gemini as backup, on every image prompt; fails closed |
| 5 | Human approval | agent changing files by itself | interrupt asks yes/no before write/edit/move tools (and ticket booking) |
| 6 | Secret redaction | API keys leaking into replies | redacted while streaming and in the saved history |
| 7 | Logging + red-team tests | attacks going unnoticed | `[guard]` JSON log lines, verdicts in LangSmith traces, live attack suite |

```
START → input_guard ─(blocked)→ END
            └(allowed)→ manage_context → chat_node ⇄ tools (guarded) → output_guard → END
```

Tests: `python -m pytest test_guardrails.py` (offline) and `python -m pytest test_redteam.py -s` (live attacks).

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
| `MAX_PDF_MB` | `10` | Largest PDF that can be attached |
| `MAX_TOOL_ROUNDS_PER_TURN` | `5` | Tool-call rounds allowed per message |
| `MAX_IMAGES_PER_SESSION` | `5` | Images per visitor session (demo mode) |
| `MAX_IMAGES_PER_DAY` | `100` | Images per day across the app (demo mode) |
| `PROMPT_GUARD_THRESHOLD` | `0.9` | Injection score (0–1) at which input or tool output is blocked |
| `POLICY_CHECK_USER_MESSAGES` | `false` | Also policy-check every user message (Groq allows only 3 safeguard requests/min) |
