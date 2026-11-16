"""Embedding dense bằng sentence-transformers (bge-m3)."""
import threading
from collections.abc import Sequence

from sentence_transformers import SentenceTransformer

from src.features.legal_qa.domain.interfaces import IEmbedder


class SentenceTransformersEmbedder(IEmbedder):
    """bge-m3 dense, vector chuẩn hoá L2 (1024 chiều).

    Attributes:
        model_name (str): Tên model.
        batch_size (int): Kích thước batch khi embed.
    """

    def __init__(self, model_name: str, device: str = "mps", batch_size: int = 32, max_seq_length: int = 512) -> None:
        self.model = SentenceTransformer(model_name, device=device)
        self.model.max_seq_length = max_seq_length
        self.batch_size = batch_size
        self._lock = threading.Lock()

    def embed(self, texts: Sequence[str], is_query: bool = False) -> list[list[float]]:
        """Embed văn bản; bge-m3 không cần tiền tố cho câu hỏi."""
        with self._lock:
            vecs = self.model.encode(
                list(texts), batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False
            )
        return vecs.tolist()
