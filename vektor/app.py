"""Unified entrypoint mounting Vektor's Gradio UI onto the FastAPI backend."""

import gradio as gr
from src.api import api
from src.ui import build_ui

demo = build_ui()
app = gr.mount_gradio_app(api, demo, path="/")
