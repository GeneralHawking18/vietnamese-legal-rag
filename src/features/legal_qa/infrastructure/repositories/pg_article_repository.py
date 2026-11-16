"""Kho điều luật đầy đủ trên Postgres."""
from collections.abc import Sequence

from src.features.legal_qa.domain.entities import LegalArticle
from src.features.legal_qa.domain.interfaces import IArticleRepository
from src.features.legal_qa.infrastructure.db import PgConnectionPool, ensure_schema


class PgArticleRepository(IArticleRepository):
    """Đọc/ghi bảng articles."""

    def __init__(self, pool: PgConnectionPool) -> None:
        self.pool = pool
        ensure_schema(pool, "chunks")

    def save_many(self, articles: Sequence[LegalArticle]) -> None:
        """Ghi hàng loạt điều luật (bỏ qua nếu đã có)."""
        with self.pool.conn().cursor() as cur:
            cur.executemany(
                "INSERT INTO articles (id, doc_id, title, text) VALUES (%s,%s,%s,%s) ON CONFLICT (id) DO NOTHING",
                [(a.id, a.doc_id, a.title, a.text) for a in articles],
            )

    def get_many(self, ids: Sequence[str]) -> list[LegalArticle]:
        """Lấy điều luật theo mã, giữ đúng thứ tự đầu vào."""
        rows = self.pool.conn().execute(
            "SELECT id, doc_id, title, text FROM articles WHERE id = ANY(%s)", (list(ids),)
        ).fetchall()
        by_id = {r[0]: LegalArticle(*r) for r in rows}
        return [by_id[i] for i in ids if i in by_id]
