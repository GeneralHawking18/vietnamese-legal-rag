"""Kho vector trên Postgres + pgvector (HNSW, cosine)."""
from collections.abc import Sequence

import numpy as np

from src.features.legal_qa.domain.entities import Chunk, RetrievedChunk
from src.features.legal_qa.domain.interfaces import IVectorStore
from src.features.legal_qa.infrastructure.db import PgConnectionPool, ensure_schema


class PgVectorStore(IVectorStore):
    """Lưu chunk + embedding vào một bảng.

    Attributes:
        table (str): Tên bảng ("chunks" hoặc "child_chunks").
        ef_search (int): Tham số HNSW khi truy vấn.
    """

    def __init__(self, pool: PgConnectionPool, table: str = "chunks", ef_search: int = 100) -> None:
        self.pool, self.table, self.ef_search = pool, table, ef_search
        ensure_schema(pool, table)

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        """Ghi hàng loạt chunk (ghi đè nếu trùng id)."""
        with self.pool.conn().cursor() as cur:
            cur.executemany(
                f"INSERT INTO {self.table} (id, article_id, ordinal, text, embedding) VALUES (%s,%s,%s,%s,%s) "
                "ON CONFLICT (id) DO UPDATE SET embedding = EXCLUDED.embedding, text = EXCLUDED.text",
                [(c.id, c.article_id, c.ordinal, c.text, np.asarray(v, dtype=np.float32)) for c, v in zip(chunks, vectors)],
            )

    def existing_ids(self) -> set[str]:
        """Các id chunk đã có (để ingest chạy tiếp được)."""
        return {r[0] for r in self.pool.conn().execute(f"SELECT id FROM {self.table}")}

    def build_index(self) -> None:
        """Tạo chỉ mục HNSW cosine (gọi sau khi nạp xong).

        Tắt worker song song: container Docker chỉ có 64MB /dev/shm, worker song song sẽ báo DiskFull.
        """
        c = self.pool.conn()
        c.execute("SET maintenance_work_mem = '1GB'")
        c.execute("SET max_parallel_maintenance_workers = 0")
        c.execute(
            f"CREATE INDEX IF NOT EXISTS {self.table}_hnsw ON {self.table} "
            "USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 128)"
        )

    def search(self, vector: Sequence[float], top_k: int) -> list[RetrievedChunk]:
        """Tìm top_k theo cosine; score = 1 - khoảng cách cosine."""
        c = self.pool.conn()
        c.execute(f"SET hnsw.ef_search = {max(self.ef_search, top_k)}")
        rows = c.execute(
            f"SELECT id, article_id, ordinal, text, 1 - (embedding <=> %s) FROM {self.table} "
            "ORDER BY embedding <=> %s LIMIT %s",
            (np.asarray(vector, dtype=np.float32), np.asarray(vector, dtype=np.float32), top_k),
        ).fetchall()
        return [RetrievedChunk(Chunk(r[0], r[1], r[3], r[2]), float(r[4])) for r in rows]
