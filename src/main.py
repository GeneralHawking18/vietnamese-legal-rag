"""Điểm vào FastAPI: `uv run uvicorn src.main:app`."""
from fastapi import FastAPI

from src.features.legal_qa.presentation.controllers import http_chat_controller
from src.features.legal_qa.presentation.di_container import LegalQAContainer


def create_app(container: LegalQAContainer | None = None) -> FastAPI:
    """Tạo app và wire container."""
    container = container or LegalQAContainer()
    container.wire(modules=[http_chat_controller])
    app = FastAPI(title="Chatbot pháp luật Việt Nam (RAG)")
    app.container = container
    app.include_router(http_chat_controller.router)
    return app


app = create_app()
