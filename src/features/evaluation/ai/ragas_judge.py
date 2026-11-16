"""Chấm câu trả lời bằng RAGAS 0.4.x (faithfulness, answer relevancy) qua ILLMProvider của project."""
import asyncio
from collections.abc import Sequence

from langchain_core.outputs import Generation, LLMResult
from ragas.dataset_schema import SingleTurnSample
from ragas.embeddings.base import BaseRagasEmbeddings
from ragas.llms.base import BaseRagasLLM
from ragas.metrics._answer_relevance import AnswerRelevancy
from ragas.metrics._faithfulness import Faithfulness
from ragas.run_config import RunConfig

from src.features.legal_qa.domain.interfaces import IEmbedder, ILLMProvider


class ProviderRagasLLM(BaseRagasLLM):
    """Cầu nối ILLMProvider → BaseRagasLLM (n=1, temperature do provider quyết định)."""

    def __init__(self, llm: ILLMProvider) -> None:
        super().__init__(run_config=RunConfig(timeout=300, max_retries=2, max_workers=4))
        self.llm = llm

    def generate_text(self, prompt, n=1, temperature=0.01, stop=None, callbacks=None) -> LLMResult:
        """Gọi đồng bộ."""
        return LLMResult(generations=[[Generation(text=self.llm.complete(prompt.to_string()))]])

    async def agenerate_text(self, prompt, n=1, temperature=0.01, stop=None, callbacks=None) -> LLMResult:
        """Gọi trong thread để không chặn event loop."""
        return await asyncio.to_thread(self.generate_text, prompt, n, temperature, stop, callbacks)

    def is_finished(self, response: LLMResult) -> bool:
        """Provider luôn trả hết câu."""
        return True


class ProviderRagasEmbeddings(BaseRagasEmbeddings):
    """Cầu nối IEmbedder (bge-m3 local) → BaseRagasEmbeddings."""

    def __init__(self, embedder: IEmbedder) -> None:
        super().__init__()
        self.embedder = embedder

    def embed_query(self, text: str) -> list[float]:
        """Embed câu hỏi."""
        return self.embedder.embed([text], is_query=True)[0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed văn bản."""
        return self.embedder.embed(texts)

    async def aembed_query(self, text: str) -> list[float]:
        """Bản async."""
        return await asyncio.to_thread(self.embed_query, text)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        """Bản async."""
        return await asyncio.to_thread(self.embed_documents, texts)


class RagasJudge:
    """Chấm một mẫu (câu hỏi, câu trả lời, context) bằng RAGAS.

    Attributes:
        faithfulness (Faithfulness): Câu trả lời có bám context không.
        relevancy (AnswerRelevancy): Câu trả lời có đúng trọng tâm câu hỏi không.
    """

    def __init__(self, llm: ILLMProvider, embedder: IEmbedder) -> None:
        rl = ProviderRagasLLM(llm)
        self.faithfulness = Faithfulness(llm=rl)
        self.relevancy = AnswerRelevancy(llm=rl, embeddings=ProviderRagasEmbeddings(embedder), strictness=1)

    def score(self, question: str, answer: str, contexts: Sequence[str]) -> dict[str, float | None]:
        """Trả {"faithfulness": x, "answer_relevancy": y}; lỗi một chỉ số → None."""
        sample = SingleTurnSample(user_input=question, response=answer, retrieved_contexts=list(contexts))
        out: dict[str, float | None] = {}
        for key, metric in (("faithfulness", self.faithfulness), ("answer_relevancy", self.relevancy)):
            try:
                v = asyncio.run(metric.single_turn_ascore(sample))
                out[key] = None if v != v else float(v)  # NaN → None
            except Exception as e:  # noqa: BLE001 — RAGAS ném nhiều loại lỗi parse
                from src.core.logging import logger

                logger.warning(f"[Ragas] {key} lỗi: {type(e).__name__}: {str(e)[:200]}")
                out[key] = None
        return out
