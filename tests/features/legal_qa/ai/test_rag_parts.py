import json
import pytest
from src.features.legal_qa.ai.rag.chunkers.custom_article_chunker import ArticleChunker, WindowChunker
from src.features.legal_qa.ai.rag.fusion.custom_rrf import rrf_fuse
from src.features.legal_qa.ai.rag.loaders.custom_zalo_loader import load_qrels
from src.features.legal_qa.ai.rag.retrievers.bm25s_retriever import Bm25sRetriever
from src.features.legal_qa.domain.entities import Chunk, LegalArticle, RetrievedChunk


def art(text, title="Điều 1. X"):
    return LegalArticle("d+1", "d", title, text)


def test_split_when_short_article_should_return_one_chunk():
    cs = ArticleChunker().split(art("ngắn gọn thôi"))
    assert len(cs) == 1 and cs[0].text.startswith("Điều 1. X") and cs[0].id == "d+1#0"


def test_split_when_long_article_with_clauses_should_respect_limit_and_keep_content():
    clauses = "\n".join(f"{i}. " + " ".join(f"w{i}_{j}" for j in range(660)) for i in range(1, 4))
    cs = ArticleChunker().split(art(clauses))
    body = [w for c in cs for w in c.text.split("\n", 1)[1].split()]
    assert all(len(c.text.split("\n", 1)[1].split()) <= 400 for c in cs)
    assert {f"w{i}_{j}" for i in range(1, 4) for j in range(660)} <= set(body)


def test_split_when_long_article_without_clauses_should_use_overlapping_windows():
    cs = ArticleChunker().split(art(" ".join(f"t{i}" for i in range(1000))))
    first, second = cs[0].text.split()[3:], cs[1].text.split()[3:]
    assert len(cs) >= 4 and first[-50:] == second[:50]


def test_split_when_huge_article_should_never_exceed_limit():
    cs = ArticleChunker().split(art(" ".join("từ" for _ in range(55000))))
    assert max(len(c.text.split()) for c in cs) <= 400 + 3


def test_window_chunker_short_article_returns_one():
    assert len(WindowChunker().split(art("a b c"))) == 1


def test_rrf_when_item_in_both_lists_should_rank_first_with_exact_score():
    a, b, c = (RetrievedChunk(Chunk(x, x, x, 0), 0) for x in "abc")
    out = rrf_fuse([[a, b, c], [c, a]])
    assert out[0].chunk.id == "a" and out[0].score == pytest.approx(1 / 61 + 1 / 62)


def test_bm25_when_query_matches_should_rank_matching_chunk_first(tmp_path):
    cs = [Chunk("1", "a", "Người lao động được nghỉ phép năm 12 ngày", 0),
          Chunk("2", "b", "Xử phạt vi phạm giao thông đường bộ", 0),
          Chunk("3", "c", "Thuế thu nhập doanh nghiệp", 0)]
    r = Bm25sRetriever(tmp_path); r.build(cs); r.save()
    assert Bm25sRetriever(tmp_path).load().search("nghỉ phép năm", 2)[0].chunk.id == "1"


def test_load_qrels_groups_by_query(tmp_path):
    p = tmp_path / "q.jsonl"
    p.write_text("\n".join(json.dumps({"query-id": "q", "corpus-id": c, "score": 1}) for c in "ab"))
    assert load_qrels(p) == {"q": {"a", "b"}}
