import pytest
from src.core.config import settings
from src.features.legal_qa.domain.entities import Chunk, LegalArticle
from src.features.legal_qa.infrastructure.db import PgConnectionPool
from src.features.legal_qa.infrastructure.repositories.pg_article_repository import PgArticleRepository
from src.features.legal_qa.infrastructure.repositories.pgvector_store import PgVectorStore


@pytest.mark.integration
def test_pgvector_search_when_vectors_inserted_should_order_by_cosine():
    pool = PgConnectionPool(settings.DATABASE_DSN)
    pool.conn().execute("DROP TABLE IF EXISTS test_chunks")
    st = PgVectorStore(pool, "test_chunks")
    e = lambda i: [1.0 if j == i else 0.0 for j in range(1024)]
    st.upsert([Chunk("x", "a", "x", 0), Chunk("y", "b", "y", 0)], [e(0), e(1)])
    assert [r.chunk.id for r in st.search(e(1), 2)] == ["y", "x"]
    repo = PgArticleRepository(pool)
    repo.save_many([LegalArticle("t+1", "t", "Điều 1", "abc"), LegalArticle("t+2", "t", "Điều 2", "d")])
    assert [a.id for a in repo.get_many(["t+2", "t+1", "zz"])] == ["t+2", "t+1"]
    pool.conn().execute("DROP TABLE test_chunks; DELETE FROM articles WHERE id LIKE 't+%'")
