"""Voice I/O for the chatbot.

Speech-to-text: Gemini (same GOOGLE_API_KEY as the chat model, no extra service).
Text-to-speech: Groq's Orpheus model when GROQ_API_KEY is set, otherwise edge-tts (free, no key).
If both fail, the frontend falls back to the browser's built-in speechSynthesis.
"""
import asyncio
import io
import json
import os
import re
import struct
import wave
from concurrent.futures import ThreadPoolExecutor

import requests

import edge_tts
from google import genai
from google.genai import types

STT_MODEL = os.getenv("STT_MODEL") or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
TTS_VOICE = os.getenv("TTS_VOICE", "en-US-AvaMultilingualNeural")  # edge-tts fallback voice
GROQ_TTS_MODEL = os.getenv("GROQ_TTS_MODEL", "canopylabs/orpheus-v1-english")
GROQ_TTS_VOICE = os.getenv("GROQ_TTS_VOICE", "hannah")  # autumn, diana, hannah, austin, daniel, troy
GROQ_TTS_URL = "https://api.groq.com/openai/v1/audio/speech"
GROQ_MAX_INPUT = 200  # Orpheus accepts at most 200 characters per request
#* Each 200-char chunk is one request, so keep spoken replies short enough for free-tier rate limits
MAX_SPOKEN_CHARS = int(os.getenv("MAX_SPOKEN_CHARS", "1000"))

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


def _chunk_text(text: str, limit: int = GROQ_MAX_INPUT) -> list[str]:
    """Split text into pieces of at most `limit` chars, breaking at sentences, then words."""
    chunks: list[str] = []
    current = ""
    for sentence in re.split(r"(?<=[.!?;:])\s+", text):
        while len(sentence) > limit:  # a single very long sentence: break at the last space
            cut = sentence.rfind(" ", 0, limit)
            cut = cut if cut > 0 else limit
            if current:
                chunks.append(current)
                current = ""
            chunks.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if not sentence:
            continue
        candidate = f"{current} {sentence}".strip()
        if len(candidate) <= limit:
            current = candidate
        else:
            chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return [c for c in chunks if c]


def _groq_chunk(text: str, api_key: str) -> bytes:
    response = requests.post(
        GROQ_TTS_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": GROQ_TTS_MODEL, "input": text, "voice": GROQ_TTS_VOICE, "response_format": "wav"},
        timeout=60,
    )
    if not response.ok:
        raise RuntimeError(f"Groq TTS {response.status_code}: {response.text[:200]}")
    return response.content


def _wav_pcm(clip: bytes) -> tuple[tuple[int, int, int], bytes]:
    """Return ((channels, sample width, frame rate), raw PCM) for a WAV clip.

    Groq streams its WAVs, so the header's length fields are placeholders. Read the format
    from the "fmt " chunk and take the audio as everything after the "data" chunk header.
    """
    fmt_at = clip.find(b"fmt ", 12)
    data_at = clip.find(b"data", 12)
    if fmt_at < 0 or data_at < 0:
        raise ValueError("not a WAV clip")
    channels, rate = struct.unpack_from("<HI", clip, fmt_at + 10)
    bits = struct.unpack_from("<H", clip, fmt_at + 22)[0]
    width = bits // 8
    pcm = clip[data_at + 8:]
    frame = channels * width
    return (channels, width, rate), pcm[: len(pcm) - len(pcm) % frame]


def _join_wavs(parts: list[bytes]) -> bytes:
    """Concatenate WAV clips that share one format into one WAV with a correct header."""
    out = io.BytesIO()
    with wave.open(out, "wb") as writer:
        for i, part in enumerate(parts):
            (channels, width, rate), pcm = _wav_pcm(part)
            if i == 0:
                writer.setnchannels(channels)
                writer.setsampwidth(width)
                writer.setframerate(rate)
            writer.writeframes(pcm)
    return out.getvalue()


def _synthesize_groq(text: str, api_key: str) -> bytes:
    chunks = _chunk_text(text)
    with ThreadPoolExecutor(max_workers=4) as pool:
        parts = list(pool.map(lambda chunk: _groq_chunk(chunk, api_key), chunks))
    return _join_wavs(parts)  # also gives a single clip a correct header


def audio_mime(audio: bytes) -> str:
    return "audio/wav" if audio[:4] == b"RIFF" else "audio/mp3"


def synthesize(text: str) -> bytes | None:
    """Speech audio (WAV from Groq or MP3 from edge-tts) for the text, or None if both fail."""
    if not text:
        return None

    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key:
        try:
            return _synthesize_groq(text, groq_key)
        except Exception as exc:  # rate limit, outage, etc.: fall through to edge-tts
            print(f"[voice] Groq TTS failed, falling back to edge-tts: {exc}")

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
