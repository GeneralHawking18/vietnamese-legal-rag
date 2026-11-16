"""Use case truy hồi và trả lời câu hỏi pháp luật."""
import time
from dataclasses import dataclass, replace

from src.core.logging import logger
from src.features.legal_qa.domain.entities import Answer, RetrievalResult
from src.features.legal_qa.domain.exceptions import EmptyQuestionError
from src.features.legal_qa.domain.interfaces import IAnswerGenerator, IArticleRepository, IPipelineRegistry

CONTEXT_ARTICLES = 5
DISCLAIMER = "Thông tin chỉ mang tính tham khảo, không phải tư vấn pháp lý. Dữ liệu văn bản đến năm 2021."


@dataclass
class RetrieveCommand:
    """Đầu vào truy hồi.

    Attributes:
        question (str): Câu hỏi.
        pipeline (str): Tên pipeline.
    """

    question: str
    pipeline: str = "P4_hybrid_rerank"


@dataclass
class RetrieveUseCase:
    """Chạy truy hồi bằng pipeline chọn theo tên."""

    registry: IPipelineRegistry

    def execute(self, command: RetrieveCommand) -> RetrievalResult:
        """Truy hồi; câu rỗng raise EmptyQuestionError."""
        if not command.question.strip():
            raise EmptyQuestionError()
        return self.registry.get(command.pipeline).retrieve(command.question.strip())


@dataclass
class AnswerQuestionUseCase:
    """Truy hồi → lấy 5 điều → sinh câu trả lời → kiểm tra trích dẫn.

    Attributes:
        retrieve (RetrieveUseCase): Use case truy hồi.
        articles (IArticleRepository): Kho điều luật.
        generator (IAnswerGenerator): Bộ sinh câu trả lời.
    """

    retrieve: RetrieveUseCase
    articles: IArticleRepository
    generator: IAnswerGenerator

    def execute(self, command: RetrieveCommand) -> Answer:
        """Trả Answer đã lọc trích dẫn, kèm số lượt LLM và độ trễ."""
        t0 = time.perf_counter()
        result = self.retrieve.execute(command)
        ids = result.top_articles(CONTEXT_ARTICLES)
        answer = self.generator.generate(command.question, self.articles.get_many(ids)).validate_citations(set(ids))
        logger.info(f"[Answer] {command.pipeline} refused={answer.refused} cites={len(answer.citations)}")
        return replace(answer, pipeline=command.pipeline, llm_failed=answer.llm_failed or bool(result.trace.get("llm_failed")), llm_calls=answer.llm_calls + result.llm_calls,
                       latency_ms=(time.perf_counter() - t0) * 1000, context_ids=tuple(ids))
