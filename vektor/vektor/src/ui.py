"""Gradio web interface for Vektor (Text, Voice, RAG Upload, and Tool Trace)."""

import inspect
import shutil
import uuid
from pathlib import Path
from typing import List, Tuple

import gradio as gr

from src.agent import run_agent_with_memory
from src.config import DATA_DIR, setup_logging
from src.document_loader import SUPPORTED_EXTENSIONS
from src.vector_store import index_document
from src.voice import run_voice_query, text_to_speech

logger = setup_logging()
UPLOAD_DIR = DATA_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def _new_session_id() -> str:
    return f"ui_{uuid.uuid4().hex[:10]}"


async def handle_text_chat(
    message: str,
    history: List[dict],
    session_id: str,
    speak_reply: bool,
) -> Tuple[str, List[dict], str, str | None]:
    """Process a text question through Vektor and update chat history."""
    clean_msg = (message or "").strip()
    history = history or []

    if not clean_msg:
        return "", history, "Please enter a question.", None

    history = history + [{"role": "user", "content": clean_msg}]

    try:
        result = await run_agent_with_memory(query=clean_msg, thread_id=session_id)
        answer = result["answer"]
        tools = result["tools_used"]
        tools_label = ", ".join(tools) if tools else "None (direct response)"

        display_answer = answer
        if tools:
            display_answer += f"\n\n*Tools used: `{tools_label}`*"

        history = history + [{"role": "assistant", "content": display_answer}]

        audio_out = None
        if speak_reply and answer:
            audio_out = str(text_to_speech(answer))

        return "", history, tools_label, audio_out
    except Exception as exc:
        logger.exception("UI text chat error")
        err_msg = f"Sorry, something went wrong: {exc}"
        history = history + [{"role": "assistant", "content": err_msg}]
        return "", history, "Error", None


async def handle_voice_chat(
    audio_filepath: str | None,
    history: List[dict],
    session_id: str,
    speak_reply: bool,
) -> Tuple[List[dict], str, str | None, str | None]:
    """Process a recorded or uploaded voice question through STT -> Agent -> TTS."""
    history = history or []
    if not audio_filepath:
        return history, "No audio recorded or uploaded.", None, None

    try:
        result = await run_voice_query(audio_path=audio_filepath, thread_id=session_id)
        transcript = result["transcript"]
        answer = result["answer"]
        tools = result["tools_used"]
        tools_label = ", ".join(tools) if tools else "None (direct response)"

        display_answer = answer
        if tools:
            display_answer += f"\n\n*Tools used: `{tools_label}`*"

        history = history + [
            {"role": "user", "content": f"[Voice] {transcript}"},
            {"role": "assistant", "content": display_answer},
        ]

        audio_out = result["audio_path"] if speak_reply else None
        return history, tools_label, audio_out, None
    except Exception as exc:
        logger.exception("UI voice chat error")
        history = history + [{"role": "assistant", "content": f"Voice error: {exc}"}]
        return history, "Error", None, None


def handle_file_upload(file_path: str | None) -> str:
    """Validate and index an uploaded TXT, MD, or PDF file into ChromaDB."""
    if not file_path:
        return "Select a .txt, .md, or .pdf file first."

    src_path = Path(file_path)
    ext = src_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return f"Unsupported file type '{ext}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}"

    safe_dest = UPLOAD_DIR / src_path.name
    shutil.copy2(src_path, safe_dest)

    try:
        chunks = index_document(safe_dest)
        return f"Indexed '{src_path.name}' ({chunks} chunks ready for search)."
    except Exception as exc:
        logger.exception("UI file upload error")
        return f"Upload failed: {exc}"


def reset_session() -> Tuple[List[dict], str, str, None]:
    """Start a fresh isolated conversation thread."""
    return [], _new_session_id(), "Started new conversation session.", None


def build_ui() -> gr.Blocks:
    """Construct and return the Gradio Blocks interface."""
    chatbot_kwargs = {"label": "Vektor Chat", "height": 420}
    if "type" in inspect.signature(gr.Chatbot.__init__).parameters:
        chatbot_kwargs["type"] = "messages"

    with gr.Blocks(title="VEKTOR — AI Research & Fact-Checking Agent") as demo:
        session_state = gr.State(_new_session_id)

        gr.Markdown(
            "# VEKTOR — Multimodal Corrective RAG + MCP Agent\n"
            "Ask questions by **text or voice**, upload **PDF/TXT/MD** documents, "
            "and verify facts with **citations**."
        )

        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(**chatbot_kwargs)

                with gr.Row():
                    msg_box = gr.Textbox(
                        placeholder="Ask Vektor about your documents, live news, math, or saved notes...",
                        label="Message",
                        scale=4,
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=1)

                with gr.Row():
                    voice_input = gr.Audio(
                        sources=["microphone", "upload"],
                        type="filepath",
                        label="Voice Input (Record or Upload)",
                    )
                    voice_btn = gr.Button("Ask by Voice")

                audio_output = gr.Audio(
                    label="Spoken Response (TTS)",
                    autoplay=True,
                    interactive=False,
                )

            with gr.Column(scale=1):
                speak_toggle = gr.Checkbox(label="Enable Voice Reply (TTS)", value=True)
                tools_box = gr.Textbox(label="Last MCP Tools Executed", interactive=False)
                new_chat_btn = gr.Button("New Chat Session")

                gr.Markdown("### Knowledge Base Upload")
                doc_upload = gr.File(
                    label="Upload .txt, .md, or .pdf",
                    file_types=[".txt", ".md", ".pdf"],
                    type="filepath",
                )
                upload_status = gr.Textbox(label="Upload Status", interactive=False)

        send_btn.click(
            fn=handle_text_chat,
            inputs=[msg_box, chatbot, session_state, speak_toggle],
            outputs=[msg_box, chatbot, tools_box, audio_output],
        )
        msg_box.submit(
            fn=handle_text_chat,
            inputs=[msg_box, chatbot, session_state, speak_toggle],
            outputs=[msg_box, chatbot, tools_box, audio_output],
        )
        voice_btn.click(
            fn=handle_voice_chat,
            inputs=[voice_input, chatbot, session_state, speak_toggle],
            outputs=[chatbot, tools_box, audio_output, voice_input],
        )
        doc_upload.change(
            fn=handle_file_upload,
            inputs=[doc_upload],
            outputs=[upload_status],
        )
        new_chat_btn.click(
            fn=reset_session,
            inputs=[],
            outputs=[chatbot, session_state, tools_box, audio_output],
        )

    return demo
