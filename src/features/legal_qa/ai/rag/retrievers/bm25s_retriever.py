"""BM25 bằng thư viện bm25s, token hoá bằng pyvi."""
import json
from collections.abc import Sequence
from pathlib import Path

import bm25s

from src.features.legal_qa.ai.rag.tokenizers.pyvi_tokenizer import vi_tokenize
from src.features.legal_qa.domain.entities import Chunk, RetrievedChunk
from src.features.legal_qa.domain.interfaces import ISparseRetriever


class Bm25sRetriever(ISparseRetriever):
    """Chỉ mục BM25 trên chunk, lưu/đọc từ thư mục.

    Attributes:
        index_dir (Path): Thư mục lưu chỉ mục.
    """

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = Path(index_dir)
        self.model: bm25s.BM25 | None = None
        self.chunks: list[Chunk] = []

    def build(self, chunks: Sequence[Chunk]) -> None:
        """Tạo chỉ mục BM25 từ chunk (tách từ bằng pyvi)."""
        self.chunks = list(chunks)
        self.model = bm25s.BM25(k1=1.2, b=0.75)
        self.model.index([vi_tokenize(c.text) for c in self.chunks], show_progress=False)

    def save(self) -> None:
        """Lưu chỉ mục và danh sách chunk ra đĩa."""
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.model.save(str(self.index_dir / "bm25"))
        with open(self.index_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c.__dict__, ensure_ascii=False) + "\n")

    def load(self) -> "Bm25sRetriever":
        """Đọc chỉ mục từ đĩa."""
        self.model = bm25s.BM25.load(str(self.index_dir / "bm25"))
        with open(self.index_dir / "chunks.jsonl", encoding="utf-8") as f:
            self.chunks = [Chunk(**json.loads(l)) for l in f]
        return self

    def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """Tìm top_k chunk theo BM25."""
        tokens = vi_tokenize(query)
        if not tokens:
            return []
        k = min(top_k, len(self.chunks))
        docs, scores = self.model.retrieve([tokens], k=k, show_progress=False)
        return [RetrievedChunk(self.chunks[int(d)], float(s)) for d, s in zip(docs[0], scores[0]) if s > 0]
