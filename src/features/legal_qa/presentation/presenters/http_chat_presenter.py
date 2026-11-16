"""Pydantic schemas cho API chat."""
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Câu hỏi từ client."""

    question: str = Field(min_length=1, max_length=2000)
    pipeline: str = "P4_hybrid_rerank"


class CitationOut(BaseModel):
    """Trích dẫn trả về."""

    article_id: str
    title: str
    quote: str


class ChatResponse(BaseModel):
    """Câu trả lời trả về."""

    answer: str
    citations: list[CitationOut]
    pipeline: str
    refused: bool
    latency_ms: float
    llm_calls: int
    disclaimer: str
