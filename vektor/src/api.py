"""FastAPI backend exposing Vektor's chat, document upload, and voice endpoints."""

import re
import uuid
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.agent import run_agent_with_memory
from src.config import DATA_DIR, setup_logging
from src.document_loader import SUPPORTED_EXTENSIONS
from src.vector_store import index_document
from src.voice import AUDIO_DIR, run_voice_query, text_to_speech

logger = setup_logging()

UPLOAD_DIR = DATA_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
_SESSION_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_AUDIO_EXTS = {".mp3", ".wav", ".ogg", ".webm", ".m4a", ".flac"}

api = FastAPI(
    title="VEKTOR AI Research Agent API",
    description="Corrective RAG + MCP + Persistent Memory + Voice API",
    version="1.0.0",
)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    session_id: str = Field(default="default", pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    speak: bool = False


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    tools_used: List[str]
    audio_url: Optional[str] = None


class UploadResponse(BaseModel):
    filename: str
    chunks_indexed: int


class VoiceResponse(BaseModel):
    session_id: str
    transcript: str
    answer: str
    tools_used: List[str]
    audio_url: str


@api.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "ok", "service": "vektor-api"}


@api.post("/api/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """Upload a .txt, .md, or .pdf file and index it into ChromaDB."""
    raw_name = Path(file.filename or "").name
    if not raw_name:
        raise HTTPException(status_code=400, detail="Missing filename.")

    ext = Path(raw_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 10 MB limit.")

    safe_path = UPLOAD_DIR / raw_name
    safe_path.write_bytes(content)

    try:
        chunks = index_document(safe_path)
    except Exception as exc:
        logger.exception("Document indexing failed")
        raise HTTPException(status_code=500, detail=f"Indexing failed: {exc}") from exc

    return UploadResponse(filename=raw_name, chunks_indexed=chunks)


@api.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest):
    """Send a text message to Vektor and optionally synthesize spoken audio."""
    clean_msg = req.message.strip()
    if not clean_msg:
        raise HTTPException(status_code=400, detail="Message cannot be blank.")

    try:
        result = await run_agent_with_memory(query=clean_msg, thread_id=req.session_id)
        audio_url = None
        if req.speak and result["answer"]:
            audio_file = text_to_speech(result["answer"])
            audio_url = f"/api/audio/{audio_file.name}"

        return ChatResponse(
            session_id=req.session_id,
            answer=result["answer"],
            tools_used=result["tools_used"],
            audio_url=audio_url,
        )
    except Exception as exc:
        logger.exception("Chat request failed")
        raise HTTPException(status_code=500, detail=f"Agent error: {exc}") from exc


@api.post("/api/voice", response_model=VoiceResponse)
async def voice_endpoint(
    audio: UploadFile = File(...),
    session_id: str = Form(default="voice_default"),
):
    """Process a spoken audio file (STT -> Agent -> TTS) and return text + audio URL."""
    if not _SESSION_PATTERN.match(session_id):
        raise HTTPException(status_code=400, detail="Invalid session_id format.")

    raw_name = Path(audio.filename or "input.mp3").name
    ext = Path(raw_name).suffix.lower()
    if ext not in _AUDIO_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported audio format '{ext}'.")

    data = await audio.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded audio is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Audio exceeds 10 MB limit.")

    temp_audio = AUDIO_DIR / f"upload_{uuid.uuid4().hex[:8]}{ext}"
    temp_audio.write_bytes(data)

    try:
        result = await run_voice_query(audio_path=temp_audio, thread_id=session_id)
        out_name = Path(result["audio_path"]).name
        return VoiceResponse(
            session_id=session_id,
            transcript=result["transcript"],
            answer=result["answer"],
            tools_used=result["tools_used"],
            audio_url=f"/api/audio/{out_name}",
        )
    except Exception as exc:
        logger.exception("Voice request failed")
        raise HTTPException(status_code=500, detail=f"Voice processing failed: {exc}") from exc


@api.get("/api/audio/{filename}")
async def get_audio(filename: str):
    """Serve generated MP3 replies safely from AUDIO_DIR."""
    if not re.match(r"^[a-zA-Z0-9_-]+\.mp3$", filename):
        raise HTTPException(status_code=400, detail="Invalid audio filename.")

    target = (AUDIO_DIR / filename).resolve()
    if target.parent != AUDIO_DIR.resolve() or not target.exists():
        raise HTTPException(status_code=404, detail="Audio file not found.")

    return FileResponse(path=str(target), media_type="audio/mpeg", filename=filename)
