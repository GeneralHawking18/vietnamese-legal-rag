"""Cross-encoder rerank bằng sentence-transformers (bge-reranker-v2-m3)."""
import threading
from collections.abc import Sequence

from sentence_transformers import CrossEncoder

from src.features.legal_qa.domain.entities import RetrievedChunk
from src.features.legal_qa.domain.interfaces import IReranker


class SentenceTransformersReranker(IReranker):
    """Chấm lại cặp (câu hỏi, chunk).

    Attributes:
        model_name (str): Tên model cross-encoder.
        device (str): Thiết bị chạy.
    """

    def __init__(self, model_name: str, device: str = "mps", max_length: int = 512, batch_size: int = 16) -> None:
        self.model = CrossEncoder(model_name, device=device, max_length=max_length)
        self.batch_size = batch_size
        self._lock = threading.Lock()

    def rerank(self, query: str, chunks: Sequence[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        """Trả top_k chunk theo điểm cross-encoder (sigmoid 0..1)."""
        if not chunks:
            return []
        with self._lock:
            scores = self.model.predict(
                [(query, rc.chunk.text) for rc in chunks], batch_size=self.batch_size, show_progress_bar=False
            )
        ranked = sorted(zip(chunks, scores), key=lambda x: float(x[1]), reverse=True)[:top_k]
        return [RetrievedChunk(rc.chunk, float(s)) for rc, s in ranked]
