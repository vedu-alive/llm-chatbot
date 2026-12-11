"""Voice I/O for the chatbot.

Speech-to-text: Gemini (same GOOGLE_API_KEY as the chat model, no extra service).
Text-to-speech: edge-tts (free, no key). If it fails, the frontend falls back to the
browser's built-in speechSynthesis, so a reply is still spoken.
"""
import asyncio
import json
import os
import re

import edge_tts
from google import genai
from google.genai import types

STT_MODEL = os.getenv("STT_MODEL") or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
TTS_VOICE = os.getenv("TTS_VOICE", "en-US-AriaNeural")
MAX_SPOKEN_CHARS = int(os.getenv("MAX_SPOKEN_CHARS", "2500"))

_TRANSCRIBE_PROMPT = (
    "Transcribe the speech in this audio verbatim, in the language it is spoken in. "
    "Return only the transcript, with no commentary. "
    "If there is no intelligible speech, return nothing."
)

_client: genai.Client | None = None


def _get_client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))
    return _client


def transcribe(audio_bytes: bytes, mime_type: str = "audio/wav") -> str:
    """Return the transcript of a recording, or "" if nothing intelligible was said."""
    if not audio_bytes:
        return ""
    response = _get_client().models.generate_content(
        model=STT_MODEL,
        contents=[types.Part.from_bytes(data=audio_bytes, mime_type=mime_type or "audio/wav"), _TRANSCRIBE_PROMPT],
        config=types.GenerateContentConfig(temperature=0),
    )
    return (response.text or "").strip()


def to_speech_text(markdown: str) -> str:
    """Turn a markdown reply into text that sounds natural when read aloud."""
    text = re.sub(r"```.*?```", " (code shown on screen) ", markdown, flags=re.S)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)          # [label](url) -> label
    text = re.sub(r"https?://\S+", "link", text)
    text = re.sub(r"^\s{0,3}(#{1,6}|>|[-*+]|\d+\.)\s+", "", text, flags=re.M)  # headings, quotes, list markers
    text = re.sub(r"[`*_~|#]", "", text)
    #* Each line (heading, bullet) becomes its own sentence so the voice pauses between them
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    text = " ".join(line if line[-1] in ".!?:;," else line + "." for line in lines)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > MAX_SPOKEN_CHARS:
        cut = text[:MAX_SPOKEN_CHARS]
        end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
        text = (cut[: end + 1] if end > 0 else cut) + " The rest is on screen."
    return text


def synthesize(text: str) -> bytes | None:
    """MP3 bytes for the text via edge-tts, or None if the service is unavailable."""
    if not text:
        return None

    async def _run() -> bytes:
        audio = b""
        async for chunk in edge_tts.Communicate(text, TTS_VOICE).stream():
            if chunk["type"] == "audio":
                audio += chunk["data"]
        return audio

    try:
        return asyncio.run(_run()) or None
    except Exception as exc:  # network block, service change, etc.
        print(f"[voice] edge-tts failed: {exc}")
        return None


def browser_speech_html(text: str) -> str:
    """HTML/JS that reads the text with the browser's built-in speech synthesis."""
    payload = json.dumps(text).replace("</", "<\\/")
    return (
        "<script>(() => { if (!('speechSynthesis' in window)) return;"
        f" const u = new SpeechSynthesisUtterance({payload});"
        " window.speechSynthesis.cancel(); window.speechSynthesis.speak(u); })();</script>"
    )
