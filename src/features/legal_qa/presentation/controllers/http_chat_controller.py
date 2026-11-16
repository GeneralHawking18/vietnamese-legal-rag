"""Router FastAPI cho chatbot pháp luật."""
from dependency_injector.wiring import Provide, inject
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.concurrency import run_in_threadpool

from src.features.legal_qa.application.use_cases.answer_question import (
    DISCLAIMER, AnswerQuestionUseCase, RetrieveCommand,
)
from src.features.legal_qa.domain.exceptions import EmptyQuestionError, LLMProviderError, PipelineNotFoundError
from src.features.legal_qa.presentation.di_container import LegalQAContainer
from src.features.legal_qa.presentation.presenters.http_chat_presenter import ChatRequest, ChatResponse, CitationOut

router = APIRouter(tags=["Chat"])


@router.post("/chat", response_model=ChatResponse)
@inject
async def chat(
    request: ChatRequest,
    use_case: AnswerQuestionUseCase = Depends(Provide[LegalQAContainer.answer_use_case]),
) -> ChatResponse:
    """Hỏi đáp: request → command → use case → response."""
    try:
        a = await run_in_threadpool(use_case.execute, RetrieveCommand(request.question, request.pipeline))
    except PipelineNotFoundError as e:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(e)) from e
    except EmptyQuestionError as e:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(e)) from e
    except LLMProviderError as e:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "LLM tạm thời không khả dụng.") from e
    return ChatResponse(
        answer=a.text, citations=[CitationOut(**c.__dict__) for c in a.citations], pipeline=a.pipeline,
        refused=a.refused, latency_ms=round(a.latency_ms, 1), llm_calls=a.llm_calls, disclaimer=DISCLAIMER,
    )


@router.get("/pipelines")
@inject
async def list_pipelines(registry=Depends(Provide[LegalQAContainer.registry])) -> list[str]:
    """Liệt kê pipeline."""
    return registry.names()
