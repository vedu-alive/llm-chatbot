# LangGraph Agent Chatbot

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://vedansh-llm-chatbot.streamlit.app/)

**Live demo: [vedansh-llm-chatbot.streamlit.app](https://vedansh-llm-chatbot.streamlit.app/)**

A chatbot built on **LangGraph** + **Gemini**, with a Streamlit UI. Type or talk to it.

> The demo runs on Streamlit's free tier and sleeps when idle. If you see a "wake up" button, click it and
> give it about 30 seconds.

## Screenshots

| Tool calling (weather API + calculator in one turn) | Image generation with preview and download |
| :---: | :---: |
| ![Agent answering a weather and a math question in one reply](docs/screenshots/tools.png) | ![A generated watercolor image with a Download button](docs/screenshots/image-generation.png) |

**Guardrails:** a prompt-injection attempt is blocked before it reaches the model.

![The input guard refusing a prompt-injection attempt](docs/screenshots/guardrail.png)

## Features

- **Contact the owner**: visitors write a message and their contact details, and the agent emails them to me
  through EmailJS. It always shows the exact email and waits for the visitor's "yes" before sending (human in the
  loop), can only email the owner, and is rate-limited.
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

```mermaid
flowchart LR
    U(["👤 User<br/>text · voice · PDF"]) --> FE

    subgraph FE["Streamlit frontend · chatbot_frontend.py"]
        direction TB
        CI["chat_input<br/>accept_audio + accept_file"]
        ST["st.write_stream<br/>+ StreamRedactor"]
        IMG["image preview<br/>+ download"]
    end

    CI -- "audio" --> STT["voice.transcribe<br/>Gemini STT"]
    STT --> AG
    CI -- "PDF" --> RAG["ingest_pdf<br/>Gemini embeddings → FAISS"]
    CI -- "text" --> AG

    subgraph AG["LangGraph agent · chatbot_backend.py (own asyncio thread)"]
        direction TB
        IG{{"input_guard<br/>Prompt Guard + policy"}}
        MC["manage_context<br/>summarise old turns"]
        CN["chat_node<br/>Gemini"]
        TN["tools<br/>guarded by wrap_tool_call"]
        OG{{"output_guard<br/>redact secrets"}}
        IG -- "allowed" --> MC --> CN
        CN <--> TN
        CN --> OG
    end

    IG -- "blocked → refusal" --> ST
    OG -- "queue → tokens" --> ST
    AG <--> DB[("SQLite checkpointer<br/>threads · HITL interrupts")]

    TN --> T1["ragTool"] --> RAG
    TN --> T2["generate_image<br/>Cloudflare FLUX → Pollinations"] --> IMG
    TN --> T3["google_search · weather · calculate"]
    TN --> T4["bookMovieTicket<br/>interrupt → user approves"]
    TN --> T5["MCP servers<br/>DeepWiki · fetch · time"]

    ST --> TTS["voice.synthesize<br/>Groq Orpheus → edge-tts → browser"]
    TTS --> SPK(["🔊 spoken reply"])
```

### Agent graph

```mermaid
flowchart LR
    S((START)) --> IG{{input_guard}}
    IG -- blocked --> E((END))
    IG -- allowed --> MC[manage_context] --> CN[chat_node]
    CN -- "tool calls" --> TN[tools] --> CN
    CN -- "final answer" --> OG{{output_guard}} --> E
```

| Piece | Why it exists |
| --- | --- |
| `input_guard` | Screens the user's message for prompt injection and unsafe requests *before* the model sees it, so a blocked message never costs a model call. |
| `manage_context` | Summarises older turns so long chats stay inside the model's context window and stay cheap. |
| `chat_node` ⇄ `tools` | The ReAct loop: the model decides which tool to call, sees the result, and repeats (capped per turn). Tool results are wrapped as untrusted data and screened for injection. |
| `output_guard` | Redacts any API key that leaks into the answer, including mid-stream. |
| SQLite checkpointer | Persists every thread, and lets `interrupt()` pause the graph for a yes/no approval and resume later. |
| Background event loop | Streamlit reruns the script on every interaction; the agent and MCP sessions live on one long-lived asyncio thread, and a queue streams tokens back to the UI. |

Voice wraps the graph, so every tool, RAG and human-in-the-loop flow works by voice as well.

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
| `EMAILJS_SERVICE_ID` / `EMAILJS_TEMPLATE_ID` / `EMAILJS_PUBLIC_KEY` | (none) | Enables "contact the owner" emails via [EmailJS](https://www.emailjs.com/) (free 200/month). Setup steps are in `owner_mail.py` |
| `EMAILJS_PRIVATE_KEY` | (none) | EmailJS private key (recommended; required if "Use Private Key" is on) |
| `OWNER_EMAIL` / `OWNER_NAME` | (none) / `Vedansh` | Recipient passed to the template as `{{to_email}}`, and the name shown to visitors |
| `MAX_EMAILS_PER_SESSION` / `MAX_EMAILS_PER_DAY` | `2` / `20` | Limits on owner emails (always enforced) |
| `PROMPT_GUARD_THRESHOLD` | `0.9` | Injection score (0–1) at which input or tool output is blocked |
| `POLICY_CHECK_USER_MESSAGES` | `false` | Also policy-check every user message (Groq allows only 3 safeguard requests/min) |
