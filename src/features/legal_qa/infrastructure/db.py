"""Kết nối và schema Postgres + pgvector."""
import threading

import psycopg
from pgvector.psycopg import register_vector

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS articles (id text PRIMARY KEY, doc_id text, title text, text text);
CREATE TABLE IF NOT EXISTS {table} (
  id text PRIMARY KEY, article_id text NOT NULL, ordinal int, text text, embedding vector(1024)
);
"""


class PgConnectionPool:
    """Một kết nối cho mỗi luồng (đủ cho benchmark đa luồng ở quy mô này).

    Attributes:
        dsn (str): Chuỗi kết nối.
    """

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn
        self._local = threading.local()

    def conn(self) -> psycopg.Connection:
        """Lấy kết nối của luồng hiện tại (autocommit, đã đăng ký kiểu vector)."""
        c = getattr(self._local, "c", None)
        if c is None or c.closed:
            c = psycopg.connect(self.dsn, autocommit=True)
            c.execute("CREATE EXTENSION IF NOT EXISTS vector")
            register_vector(c)
            self._local.c = c
        return c


def ensure_schema(pool: PgConnectionPool, table: str) -> None:
    """Tạo bảng nếu chưa có."""
    pool.conn().execute(SCHEMA.format(table=table))
