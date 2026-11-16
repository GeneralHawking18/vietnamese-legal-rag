"""Nạp kho: lưu điều luật, cắt chunk, embed vào pgvector, dựng BM25. Chạy tiếp được."""
from collections.abc import Iterable

from src.core.logging import logger
from src.features.legal_qa.ai.rag.retrievers.bm25s_retriever import Bm25sRetriever
from src.features.legal_qa.domain.entities import LegalArticle
from src.features.legal_qa.domain.interfaces import IChunker, IEmbedder


class CorpusIndexer:
    """Dựng một bộ chỉ mục (dense + BM25) cho một kiểu chunk.

    Attributes:
        chunker (IChunker): Cách cắt.
        embedder (IEmbedder): Embedder.
        store: PgVectorStore (có existing_ids/build_index).
        bm25 (Bm25sRetriever): Chỉ mục BM25.
        batch (int): Số chunk mỗi lần embed.
    """

    def __init__(self, chunker: IChunker, embedder: IEmbedder, store, bm25: Bm25sRetriever, batch: int = 256) -> None:
        self.chunker, self.embedder, self.store, self.bm25, self.batch = chunker, embedder, store, bm25, batch

    def run(self, articles: Iterable[LegalArticle]) -> int:
        """Cắt, embed phần còn thiếu, tạo HNSW, dựng BM25. Trả số chunk."""
        chunks = [c for a in articles for c in self.chunker.split(a)]
        done = self.store.existing_ids()
        todo = [c for c in chunks if c.id not in done]
        logger.info(f"[Indexer:{self.store.table}] {len(chunks)} chunk, cần embed {len(todo)}")
        todo.sort(key=lambda c: len(c.text))  # gom độ dài gần nhau → nhanh hơn
        for i in range(0, len(todo), self.batch):
            part = todo[i : i + self.batch]
            self.store.upsert(part, self.embedder.embed([c.text for c in part]))
            if (i // self.batch) % 20 == 0:
                logger.info(f"[Indexer:{self.store.table}] {i + len(part)}/{len(todo)}")
        self.store.build_index()
        self.bm25.build(chunks)
        self.bm25.save()
        return len(chunks)
