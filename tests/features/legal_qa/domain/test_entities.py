from src.features.legal_qa.domain.entities import Answer, Chunk, Citation, RetrievalResult, RetrievedChunk


def rc(cid, aid, s):
    return RetrievedChunk(Chunk(cid, aid, "t", 0), s)


def test_top_articles_when_chunks_share_article_should_dedupe_keep_best_rank():
    r = RetrievalResult([rc("a#0", "a", 9), rc("b#0", "b", 8), rc("a#1", "a", 7), rc("c#0", "c", 6)])
    assert r.top_articles(2) == ["a", "b"]
    assert r.top_articles(10) == ["a", "b", "c"]


def test_validate_citations_when_unknown_ids_should_drop_and_refuse_if_empty():
    ans = Answer("x", [Citation("a", "t", "q"), Citation("z", "t", "q")], refused=False)
    kept = ans.validate_citations({"a"})
    assert [c.article_id for c in kept.citations] == ["a"] and not kept.refused
    assert ans.validate_citations({"b"}).refused
