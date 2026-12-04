"""Voice interface utilities: Speech-to-Text (Gemini) and Text-to-Speech (gTTS)."""

import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from google import genai
from google.genai import types
from gtts import gTTS
from langchain_core.tools import BaseTool

from src.agent import run_agent_with_memory
from src.config import DATA_DIR, DEFAULT_CHAT_MODEL, load_api_key

AUDIO_DIR = DATA_DIR / "audio"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

_MIME_TYPES = {
    ".mp3": "audio/mp3",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".webm": "audio/webm",
    ".m4a": "audio/mp4",
    ".flac": "audio/flac",
}


def _clean_text_for_speech(text: str) -> str:
    """Remove markdown formatting and raw URLs so spoken audio sounds natural."""
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    cleaned = re.sub(r"[*`#_~>]+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:1500]


def text_to_speech(
    text: str,
    output_path: Optional[str | Path] = None,
    lang: str = "en",
) -> Path:
    """Convert text into an MP3 audio file using gTTS."""
    spoken_text = _clean_text_for_speech(text)
    if not spoken_text:
        raise ValueError("Cannot generate speech from empty text.")

    target = Path(output_path) if output_path else AUDIO_DIR / f"vektor_{uuid.uuid4().hex[:8]}.mp3"
    target.parent.mkdir(parents=True, exist_ok=True)

    tts = gTTS(text=spoken_text, lang=lang, slow=False)
    tts.save(str(target))
    return target


def speech_to_text(audio_path: str | Path) -> str:
    """Transcribe an audio file to text using Gemini multimodal audio understanding."""
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    audio_bytes = path.read_bytes()
    if not audio_bytes:
        raise ValueError("Audio file is empty.")
    if len(audio_bytes) > 20 * 1024 * 1024:
        raise ValueError("Audio file exceeds 20 MB inline limit.")

    mime_type = _MIME_TYPES.get(path.suffix.lower(), "audio/wav")

    load_api_key()
    client = genai.Client()
    response = client.models.generate_content(
        model=DEFAULT_CHAT_MODEL,
        contents=[
            "Transcribe the spoken audio accurately into plain text. Return only the transcription.",
            types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
        ],
    )
    transcript = (response.text or "").strip()
    if not transcript:
        raise ValueError("Could not transcribe any speech from the audio.")
    return transcript


async def run_voice_query(
    audio_path: str | Path,
    thread_id: str = "voice_session",
    tools: Optional[List[BaseTool]] = None,
) -> Dict[str, Any]:
    """Full voice workflow: Audio -> STT -> LangGraph Agent -> TTS -> Audio."""
    transcript = speech_to_text(audio_path)
    agent_result = await run_agent_with_memory(
        query=transcript,
        thread_id=thread_id,
        tools=tools,
    )
    answer_text = agent_result["answer"]
    reply_audio = text_to_speech(answer_text)

    return {
        "transcript": transcript,
        "answer": answer_text,
        "tools_used": agent_result["tools_used"],
        "audio_path": str(reply_audio),
    }
