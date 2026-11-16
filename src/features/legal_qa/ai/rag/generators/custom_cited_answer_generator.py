"""Sinh câu trả lời JSON có trích dẫn từ các điều luật."""
from collections.abc import Sequence

from src.core.logging import logger
from src.features.legal_qa.ai.providers import prompts
from src.features.legal_qa.ai.providers.json_utils import parse_json_loose
from src.features.legal_qa.domain.entities import Answer, Citation, LegalArticle
from src.features.legal_qa.domain.exceptions import LLMProviderError
from src.features.legal_qa.domain.interfaces import IAnswerGenerator, ILLMProvider


class CitedAnswerGenerator(IAnswerGenerator):
    """Prompt cố định cho mọi pipeline; thử lại 1 lần nếu JSON hỏng.

    Attributes:
        llm (ILLMProvider): Provider LLM.
        max_words_per_article (int): Cắt bớt điều quá dài khi đưa vào context.
    """

    def __init__(self, llm: ILLMProvider, max_words_per_article: int = 600) -> None:
        self.llm, self.max_words = llm, max_words_per_article

    def generate(self, question: str, articles: Sequence[LegalArticle]) -> Answer:
        """Sinh câu trả lời; llm_calls = số lượt gọi thật đã dùng."""
        titles = {a.id: a.title for a in articles}
        context = "\n\n".join(
            f"[{a.id}] {a.title}\n{' '.join(a.text.split()[: self.max_words])}" for a in articles
        )
        prompt = prompts.ANSWER.format(context=context, q=question)
        calls, failed = 0, False
        for attempt in range(2):
            calls += 1
            try:
                raw = self.llm.complete(prompt if attempt == 0 else prompt + "\n\nCHỈ in JSON hợp lệ.", prompts.SYSTEM_VI)
            except LLMProviderError as e:
                logger.warning(f"[Generator] gọi LLM lỗi: {e}")
                failed = True
                continue
            try:
                d = parse_json_loose(raw)
                if not isinstance(d, dict):
                    raise LLMProviderError("JSON không phải object")
                cits = [Citation(c.get("article_id", ""), titles.get(c.get("article_id", ""), ""), c.get("quote", ""))
                        for c in d.get("citations", []) if isinstance(c, dict)]
                return Answer(text=str(d.get("answer", "")), citations=cits, refused=bool(d.get("insufficient")),
                              llm_calls=calls)
            except LLMProviderError as e:
                logger.warning(f"[Generator] lượt {attempt + 1} lỗi: {e}")
        return Answer(text="Xin lỗi, hệ thống chưa tạo được câu trả lời hợp lệ.", citations=[], refused=True,
                      llm_calls=calls, llm_failed=failed)
