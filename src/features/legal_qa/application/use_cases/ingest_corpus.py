"""Use case nạp kho văn bản luật."""
from dataclasses import dataclass
from pathlib import Path

from src.core.logging import logger
from src.features.legal_qa.ai.rag.loaders.custom_zalo_loader import load_corpus


@dataclass
class IngestCommand:
    """Đầu vào nạp kho.

    Attributes:
        corpus_path (Path): Đường dẫn corpus.jsonl.
        limit (int | None): Chỉ nạp n điều đầu (để thử nhanh).
    """

    corpus_path: Path
    limit: int | None = None


@dataclass
class IngestCorpusUseCase:
    """Lưu điều luật rồi chạy từng bộ chỉ mục (chunk chính, chunk con).

    Attributes:
        article_repo: Kho điều luật (có save_many).
        indexers (list): Các CorpusIndexer.
    """

    article_repo: object
    indexers: list

    def execute(self, command: IngestCommand) -> dict[str, int]:
        """Chạy nạp kho; trả số chunk theo bảng."""
        articles = list(load_corpus(command.corpus_path))[: command.limit]
        logger.info(f"[Ingest] {len(articles)} điều luật")
        self.article_repo.save_many(articles)
        return {ix.store.table: ix.run(articles) for ix in self.indexers}
