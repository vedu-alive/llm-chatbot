import streamlit as st
import queue
import os

#* Streamlit Cloud secrets -> environment variables, before the backend reads them
try:
    for _key, _value in st.secrets.items():
        if isinstance(_value, (str, int, float, bool)):
            os.environ.setdefault(_key, str(_value).strip())
except Exception:
    pass  # no secrets.toml locally: .env is used instead

from dotenv import load_dotenv
load_dotenv()

if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
    st.error(
        "GOOGLE_API_KEY is not set. Add it as a top-level secret, e.g. `GOOGLE_API_KEY = \"your-key\"` "
        "(on Streamlit Cloud: Manage app → Settings → Secrets), then reboot the app."
    )
    st.stop()

#* Styles go first so the startup skeleton below is already styled
############################################ * CSS ##############################################


st.markdown("""
<style>
/* Sidebar conversation cards */
div[data-testid="stSidebar"] div[data-testid="stVerticalBlockBorderWrapper"] {
    border: 1px solid rgba(128, 128, 128, 0.18);
    border-radius: 12px;
    margin-bottom: 6px;
    transition: all 0.2s ease;
}

div[data-testid="stSidebar"] div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: rgba(128, 128, 128, 0.5);
}

/* Compact card spacing */
div[data-testid="stSidebar"] div[data-testid="stVerticalBlockBorderWrapper"] 
div[data-testid="stVerticalBlock"] {
    gap: 6px;
}

/* Open chat button */
div[data-testid="stSidebar"] button[kind="secondary"] {
    border: none;
    background: transparent;
    text-align: left;
}

/* Delete button */
div[data-testid="stSidebar"] button {
    border-radius: 8px;
}

/* Conversation title */
.chat-title {
    font-size: 14px;
    font-weight: 600;
    line-height: 1.4;
}

/* Message preview */
.chat-preview {
    font-size: 12px;
    opacity: 0.65;
    line-height: 1.4;
}
/* Skeleton loader: grey bars with a moving shine, shown while content loads */
.skeleton { padding: 4px 0; }
.skeleton-line {
    height: 12px;
    margin: 10px 0;
    border-radius: 6px;
    background: linear-gradient(90deg,
        rgba(128, 128, 128, 0.12) 25%,
        rgba(128, 128, 128, 0.30) 37%,
        rgba(128, 128, 128, 0.12) 63%);
    background-size: 400% 100%;
    animation: skeleton-shimmer 1.4s ease infinite;
}
@keyframes skeleton-shimmer {
    0%   { background-position: 100% 50%; }
    100% { background-position: 0 50%; }
}
</style>
""", unsafe_allow_html=True)

#* Skeleton loader markup: three bars of different widths, like lines of text being loaded
SKELETON_HTML = (
    '<div class="skeleton">'
    '<div class="skeleton-line" style="width: 92%"></div>'
    '<div class="skeleton-line" style="width: 78%"></div>'
    '<div class="skeleton-line" style="width: 55%"></div>'
    '</div>'
)




#* The first load imports the backend, which starts the agent, its tools and MCP servers and takes a
#* few seconds. Show a skeleton chat meanwhile instead of a blank page. Later reruns reuse the loaded
#* module, so this only appears on the first load.
import sys
_startup_skeleton = st.empty()
if "chatbot_backend" not in sys.modules:
    with _startup_skeleton.container():
        with st.chat_message("assistant"):
            st.markdown(SKELETON_HTML, unsafe_allow_html=True)

from chatbot_backend import chatbot, _retrieveChatHistory, _retrieveConversation, submit_async_task, ingest_pdf, get_pending_interrupt, deleteConversation
import voice
import image_gen
import guardrails
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, AIMessageChunk, ToolMessage
from langgraph.types import Command
import uuid
import html
import re

_startup_skeleton.empty()  # backend ready: remove the startup skeleton

#* Public demo mode: each browser session sees only its own chats, and messages per session are capped
#* so visitors can't exhaust the API quota. Off by default for local use; the Dockerfile turns it on.
DEMO_MODE = os.getenv("DEMO_MODE", "false").lower() in ("1", "true", "yes")
#* PDFs are embedded chunk by chunk through the Gemini API, so a cap keeps one upload from using the quota
MAX_PDF_MB = int(os.getenv("MAX_PDF_MB", "10"))
MAX_MESSAGES_PER_SESSION = int(os.getenv("MAX_MESSAGES_PER_SESSION", "25"))
# first_three_str = " ".join(text.split()[:3])
############################################ * Utilities ##############################################
def generateThreadId():
    return str(uuid.uuid4())

def addChatThread(thread_id, msg):
    chat_threads = st.session_state.setdefault('chat_threads', [])
    for thread in chat_threads:
        if thread['thread_id'] == thread_id:
            thread['msg'] = msg
            return
    chat_threads.append({"thread_id": thread_id, "msg": msg})

#* Shown as the assistant's first message on every fresh load and new chat. Display-only: it is not
#* sent to the model, so it costs nothing and doesn't change the agent's behaviour.
GREETING = (
    "Hello! 👋 How can I assist you today?\n\n"
    "📬 **Connect with the owner:** write your message and your contact details here in the chat, "
    "and I'll email them to the owner."
)

def freshHistory():
    return [{"role": "assistant", "content": GREETING, "greeting": True}]

def resetChat():
    thread_id = generateThreadId()
    st.session_state['thread_id'] = thread_id
    st.session_state['message_history'] = freshHistory()

def extractText(content):
    """Return only the text from message content (str or list of content blocks like Gemini's)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return ""

def generatedImageIds(tool_message) -> list[str]:
    """Image ids produced by a generate_image tool call (its result carries only the id)."""
    if getattr(tool_message, "name", None) != "generate_image":
        return []
    return image_gen.IMAGE_ID_PATTERN.findall(extractText(tool_message.content) or str(tool_message.content))

def renderImages(image_ids, key_prefix):
    """Preview each generated image with a download button."""
    for image_id in image_ids:
        image = image_gen.load(image_id)
        if image is None:
            st.caption("🖼️ This image is no longer available (generated images are cleared when the app restarts).")
            continue
        data, mime, file_name = image
        st.image(data, width="stretch")
        st.download_button("⬇️ Download image", data=data, file_name=file_name, mime=mime,
                           key=f"dl_{key_prefix}_{image_id}")

def buildHistory(messages):
    """Checkpoint messages -> UI history, attaching generated images to the reply that follows them."""
    history, pending_images = freshHistory(), []  # reopened chats start with the greeting too
    for m in messages:
        if isinstance(m, ToolMessage):
            pending_images += generatedImageIds(m)
        elif isinstance(m, HumanMessage) and (text := extractText(m.content)):
            history.append({"role": "user", "content": text})
        elif isinstance(m, AIMessage) and ((text := extractText(m.content)) or pending_images):
            history.append({"role": "assistant", "content": text, "images": pending_images})
            pending_images = []
    return history

def loadConversation(thread_id):
    if(thread_id): 
        return _retrieveConversation(thread_id)
    return []

############################################ * Session setup ##############################################

if "message_history" not in st.session_state:
    st.session_state['message_history'] = freshHistory()

if "thread_id" not in st.session_state:
    st.session_state['thread_id'] = generateThreadId()

if "chat_threads" not in st.session_state:
    st.session_state['chat_threads'] = [] if DEMO_MODE else _retrieveChatHistory()

if "messages_sent" not in st.session_state:
    st.session_state["messages_sent"] = 0

if "ingested_docs" not in st.session_state:
    st.session_state["ingested_docs"] = {}

thread_key = str(st.session_state["thread_id"])
thread_docs = st.session_state["ingested_docs"].setdefault(thread_key, {})
selected_thread = None

if "session_id" not in st.session_state:
    st.session_state["session_id"] = generateThreadId()

CONFIG = {
    #* session_id lets the backend apply per-visitor limits (e.g. images per session)
    "configurable": {"thread_id": st.session_state['thread_id'], "session_id": st.session_state["session_id"]},
    "metadata": {"thread_id": st.session_state['thread_id']},
    "run_name": "chat_turn"
    }

############################################ * Sidebar UI ##############################################

st.sidebar.title("LangGraph Chatbot")

if st.sidebar.button("➕ New Chat", key="new_chat"):
    resetChat()
    st.rerun()

st.sidebar.header("💬 My Conversations")

active_thread_id = st.session_state.get("thread_id")

for thread in st.session_state["chat_threads"]:

    thread_id = thread["thread_id"]
    msg = str(thread["msg"] or "")

    words = msg.split()
    title = " ".join(words[:5])
    if len(words) > 5:
        title += "..."

    title = title or "New chat"

    # Message preview
    preview = msg[:65] + "..." if len(msg) > 65 else msg
    preview = preview or "No messages yet"

    is_active = thread_id == active_thread_id

    with st.sidebar.container(border=True):

        # Active conversation indicator
        if is_active:
            st.markdown("🟢 **Active conversation**")

        st.markdown(
            f'<div class="chat-title">{html.escape(title)}</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f'<div class="chat-preview">{html.escape(preview)}</div>',
            unsafe_allow_html=True
        )

        col1, col2 = st.columns([3.5, 1])

        # Open chat
        with col1:
            button_label = "● Open chat" if is_active else "Open chat"

            if st.button(
                button_label,
                key=f"open_{thread_id}",
                use_container_width=True
            ):
                st.session_state["thread_id"] = thread_id

                messages = loadConversation(thread_id)

                st.session_state["message_history"] = buildHistory(messages)

                st.rerun()

        # Delete chat
        with col2:
            if st.button(
                "🗑️",
                use_container_width=True,
                key=f"delete_{thread_id}"
                ):
                deleteConversation(thread_id)

                st.session_state["chat_threads"] = [
                    t for t in st.session_state["chat_threads"]
                    if t["thread_id"] != thread_id
                ]

                if st.session_state.get("thread_id") == thread_id:
                    st.session_state["thread_id"] = generateThreadId()
                    st.session_state["message_history"] = freshHistory()

                st.rerun()

############################################ * Main UI #################################################

for index, msg in enumerate(st.session_state['message_history']):
    with st.chat_message(msg['role']):
        for name in msg.get("attachments", []):
            st.caption(f"📎 {name}")
        if msg['content']:
            st.markdown(("🎙️ " if msg.get("voice") else "") + msg['content'])
        renderImages(msg.get("images", []), key_prefix=index)
        if msg.get("audio"):
            st.audio(msg["audio"], format=voice.audio_mime(msg["audio"]))

#* Pending human-in-the-loop interrupt for the active thread (survives reruns / thread switches)
pending_interrupt = get_pending_interrupt(st.session_state['thread_id'])
interrupt_slot = st.empty()  # cleared once the user answers
if pending_interrupt is not None:
    with interrupt_slot.container(), st.chat_message("assistant"):
        st.warning(f"⏸️ Confirmation required: {pending_interrupt}")
        #* Voice turn that ended in a confirmation request: say it once
        queued = st.session_state.pop("queued_speech", None)
        if queued:
            if queued["audio"]:
                st.audio(queued["audio"], format=voice.audio_mime(queued["audio"]), autoplay=True)
            else:
                st.html(voice.browser_speech_html(queued["text"]), unsafe_allow_javascript=True)

limit_reached = DEMO_MODE and st.session_state["messages_sent"] >= MAX_MESSAGES_PER_SESSION
if limit_reached:
    st.info(f"Demo limit of {MAX_MESSAGES_PER_SESSION} messages reached for this session. Refresh the page to start over.")

#* Which PDF this chat is answering from (set by attaching one in the chat box below).
#* A placeholder, so it can be updated in the same run when a new PDF is attached.
doc_caption = st.empty()

def showDocCaption():
    if thread_docs:
        latest_doc = list(thread_docs.values())[-1]
        doc_caption.caption(
            f"📄 Using `{latest_doc.get('filename')}` for this chat "
            f"({latest_doc.get('documents')} pages, {latest_doc.get('chunks')} chunks). Attach another PDF to replace it."
        )

showDocCaption()

submitted = st.chat_input(
    "Say or type yes or no to continue..." if pending_interrupt is not None else "Type, attach a PDF, or tap the mic...",
    disabled=limit_reached,
    accept_audio=True,
    accept_file=True,          # 📎 button in the chat box; one PDF per message
    file_type=["pdf"],
    max_upload_size=MAX_PDF_MB,
)

#* chat_input returns text plus an optional recording and attached files
user_input = None
is_voice = False
attachments: list[str] = []

#* Index an attached PDF before anything else, so a question sent with it can already use it.
#* The backend keeps one document per chat, so a new PDF replaces the previous one.
for pdf in (getattr(submitted, "files", None) or []) if submitted else []:
    if pdf.name in thread_docs:
        attachments.append(pdf.name)
        continue
    with st.status(f"Indexing `{pdf.name}`…", expanded=False) as status_box:
        try:
            thread_docs.clear()
            thread_docs[pdf.name] = ingest_pdf(pdf.getvalue(), thread_id=thread_key, filename=pdf.name)
            attachments.append(pdf.name)
            status_box.update(label=f"✅ `{pdf.name}` indexed", state="complete")
            showDocCaption()
        except Exception as exc:
            status_box.update(label=f"Couldn't read `{pdf.name}`: {exc}", state="error")

if submitted:
    recording = getattr(submitted, "audio", None)
    typed = (getattr(submitted, "text", submitted) or "").strip()
    if recording is not None:
        is_voice = True
        with st.spinner("Transcribing…"):
            try:
                user_input = voice.transcribe(recording.getvalue(), recording.type)
            except Exception as exc:
                st.error(f"Couldn't transcribe the recording: {exc}")
        if not user_input and not typed:
            st.warning("I couldn't hear anything in that recording. Please try again.")
        user_input = " ".join(part for part in (typed, user_input) if part)
    else:
        user_input = typed

#* A PDF sent without a question: show it was attached, but don't spend a model call
if attachments and not user_input:
    st.session_state['message_history'].append({"role": "user", "content": "", "attachments": attachments})
    st.session_state['message_history'].append(
        {"role": "assistant", "content": f"Got `{attachments[-1]}`. Ask me anything about it."}
    )
    st.rerun()

if(user_input):
    st.session_state["messages_sent"] += 1
    st.session_state['message_history'].append(
        {"role": "user", "content": user_input, "voice": is_voice, "attachments": attachments}
    )
    with st.chat_message("user"):
        for name in attachments:
            st.caption(f"📎 {name}")
        st.text(("🎙️ " if is_voice else "") + user_input)
    addChatThread(thread_id=st.session_state['thread_id'], msg=user_input)

    #* Resume the paused graph with the user's decision, otherwise start a normal turn.
    #* Letters only, so a spoken "Yes." still counts as "yes".
    if pending_interrupt is not None:
        interrupt_slot.empty()
        graph_input = Command(resume=re.sub(r"[^a-z]", "", user_input.lower()))
    else:
        graph_input = {"messages": [HumanMessage(content=user_input)]}

    # response = chatbot.invoke({ "messages": [HumanMessage(content=user_input)]}, config=CONFIG)
    # ai_message_generator = response['messages'][-1].text
    # st.session_state['message_history'].append({"role": "assistant", "content": ai_message})
    with st.chat_message("assistant"):
        eventQueue: queue.Queue = queue.Queue()

        async def runStream():
            try:
                async for message_chunk, metadata in chatbot.astream(
                    graph_input,
                    config=CONFIG,
                    stream_mode="messages"):
                    eventQueue.put((message_chunk, metadata))
            except Exception as exc:
                eventQueue.put(("error", exc))
            finally:
                eventQueue.put(None)

        submit_async_task(runStream())


        new_images: list[str] = []  # filled while streaming, rendered after the text

        def raw_ai_text():
            """Text of the assistant's reply as it streams in (tool calls and other nodes are skipped)."""
            while True:
                item = eventQueue.get()

                if item is None:
                    break

                chunk, metadata = item

                if chunk == "error":
                    yield f"\n[Error: {metadata}]"
                    break

                if isinstance(chunk, ToolMessage):
                    new_images.extend(generatedImageIds(chunk))
                    continue

                node = (metadata or {}).get("langgraph_node")

                #* A message blocked by input_guard never reaches chat_node; its refusal comes from the guard node
                if node == "input_guard" and isinstance(chunk, AIMessage):
                    yield extractText(chunk.content)
                    continue

                if node != "chat_node":
                    continue

                if isinstance(chunk, AIMessageChunk):
                    content = chunk.content

                    if isinstance(content, str) and content:
                        yield content

                    elif isinstance(content, list):
                        for block in content:
                            if isinstance(block, dict) and block.get("type") == "text":
                                yield block.get("text", "")

        #* Guard 6 (UI side): redact credentials while streaming. output_guard cleans the saved copy, but by
        #* then the text has already been shown, so the stream itself has to be filtered too.
        redactor = guardrails.StreamRedactor()

        #* Skeleton while the assistant thinks (and while its tools run), removed when the first words arrive
        thinking = st.empty()
        thinking.markdown(SKELETON_HTML, unsafe_allow_html=True)

        def ai_only_stream():
            for text in raw_ai_text():
                if safe := redactor.feed(text):
                    thinking.empty()
                    yield safe
            if rest := redactor.flush():
                thinking.empty()
                yield rest

        ai_message = st.write_stream(ai_only_stream())
        thinking.empty()  # also covers replies with no text (e.g. only an image, or a confirmation request)
        if not isinstance(ai_message, str):  # write_stream returns a list when nothing was streamed
            ai_message = "".join(x for x in (ai_message or []) if isinstance(x, str))
        renderImages(new_images, key_prefix="new")

        #* If the run paused on a new interrupt, the page reruns below to show the prompt
        new_interrupt = get_pending_interrupt(st.session_state['thread_id'])
        will_rerun = new_interrupt is not None

        #* Spoken in, spoken out: read the reply (and any confirmation question) aloud when the user talked
        reply_audio = None
        if is_voice:
            parts = [voice.to_speech_text(ai_message)] if ai_message else []
            if will_rerun:
                #* Prompts can be Markdown (the email preview has **From:** etc.): clean them like replies,
                #* so the voice doesn't read out asterisks
                parts.append(voice.to_speech_text(f"Please confirm: {new_interrupt}"))
            speech_text = " ".join(p for p in parts if p)
            if speech_text:
                with st.spinner("Generating voice reply…"):
                    reply_audio = voice.synthesize(speech_text)
                if will_rerun:
                    #* played by the confirmation prompt after the rerun
                    st.session_state["queued_speech"] = {"audio": reply_audio, "text": speech_text}
                    reply_audio = None
                elif reply_audio:
                    st.audio(reply_audio, format=voice.audio_mime(reply_audio), autoplay=True)
                else:
                    st.html(voice.browser_speech_html(speech_text), unsafe_allow_javascript=True)

    if ai_message or new_images:
        st.session_state['message_history'].append(
            {"role": "assistant", "content": ai_message, "audio": reply_audio, "images": new_images}
        )

    if will_rerun:
        st.rerun()
