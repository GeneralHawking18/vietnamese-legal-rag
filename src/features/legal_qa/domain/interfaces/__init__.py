"""Interfaces (ports) của feature legal_qa — chỉ Python thuần."""
import abc
from collections.abc import Sequence

from src.features.legal_qa.domain.entities import Answer, Chunk, LegalArticle, RetrievalResult, RetrievedChunk


class IChunker(abc.ABC):
    """Cắt điều luật thành chunk."""

    @abc.abstractmethod
    def split(self, article: LegalArticle) -> list[Chunk]:
        """Cắt một điều thành các chunk."""


class IEmbedder(abc.ABC):
    """Sinh vector dense."""

    @abc.abstractmethod
    def embed(self, texts: Sequence[str], is_query: bool = False) -> list[list[float]]:
        """Embed danh sách văn bản."""


class IVectorStore(abc.ABC):
    """Kho vector."""

    @abc.abstractmethod
    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        """Ghi chunk và vector."""

    @abc.abstractmethod
    def search(self, vector: Sequence[float], top_k: int) -> list[RetrievedChunk]:
        """Tìm theo cosine."""


class ISparseRetriever(abc.ABC):
    """Truy hồi từ khoá (BM25)."""

    @abc.abstractmethod
    def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """Tìm theo từ khoá."""


class IReranker(abc.ABC):
    """Xếp hạng lại bằng cross-encoder."""

    @abc.abstractmethod
    def rerank(self, query: str, chunks: Sequence[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        """Chấm lại cặp (câu hỏi, chunk) và trả top_k."""


class ILLMProvider(abc.ABC):
    """Gọi LLM sinh văn bản."""

    @abc.abstractmethod
    def complete(self, prompt: str, system: str = "") -> str:
        """Trả văn bản LLM sinh ra."""


class IArticleRepository(abc.ABC):
    """Đọc điều luật đầy đủ."""

    @abc.abstractmethod
    def get_many(self, ids: Sequence[str]) -> list[LegalArticle]:
        """Lấy điều luật theo mã, giữ thứ tự."""


class IRagPipeline(abc.ABC):
    """Một phương pháp RAG (chiến lược truy hồi)."""

    name: str

    @abc.abstractmethod
    def retrieve(self, query: str) -> RetrievalResult:
        """Truy hồi chunk cho câu hỏi."""


class IPipelineRegistry(abc.ABC):
    """Danh bạ pipeline theo tên."""

    @abc.abstractmethod
    def get(self, name: str) -> IRagPipeline:
        """Lấy pipeline; sai tên raise PipelineNotFoundError."""

    @abc.abstractmethod
    def names(self) -> list[str]:
        """Liệt kê tên pipeline."""


class IAnswerGenerator(abc.ABC):
    """Sinh câu trả lời có trích dẫn từ các điều luật."""

    @abc.abstractmethod
    def generate(self, question: str, articles: Sequence[LegalArticle]) -> Answer:
        """Sinh câu trả lời."""
