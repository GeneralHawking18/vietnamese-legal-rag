from src.features.legal_qa.ai.rag.graph.custom_citation_graph import build_citation_graph, extract_references
from src.features.legal_qa.ai.rag.pipelines.custom_pipelines import GraphExpansionPipeline
from src.features.legal_qa.domain.entities import Chunk, LegalArticle, RetrievedChunk
from tests.features.legal_qa.ai.test_pipelines import FakeKit

KNOWN = {"a/2020/nđ-cp+1", "a/2020/nđ-cp+4", "102/2009/nđ-cp+37", "a/2020/nđ-cp+9"}


def art(text, id_="a/2020/nđ-cp+1"):
    return LegalArticle(id_, id_.rsplit("+", 1)[0], "Điều 1. X", text)


def test_extract_same_doc_reference():
    assert extract_references(art("theo quy định tại Điều 4 Nghị định này"), KNOWN) == {"a/2020/nđ-cp+4"}


def test_extract_cross_doc_reference_by_number():
    t = "được quy định tại Điều 37 Nghị định số 102/2009/NĐ-CP ngày 6 tháng 11"
    assert extract_references(art(t), KNOWN) == {"102/2009/nđ-cp+37"}


def test_extract_skips_named_law_without_number_and_unknown_targets():
    assert extract_references(art("theo Điều 9 của Luật Đê điều; Điều 77 Nghị định này"), KNOWN) == set()


def test_graph_is_undirected():
    g = build_citation_graph([art("xem Điều 4"), art("không dẫn chiếu", "a/2020/nđ-cp+4")])
    assert g == {"a/2020/nđ-cp+1": ["a/2020/nđ-cp+4"], "a/2020/nđ-cp+4": ["a/2020/nđ-cp+1"]}


def test_graph_pipeline_adds_neighbor_chunks_before_rerank():
    kit = FakeKit()
    kit.sparse = type("S", (), {"chunks": [Chunk("z#0", "z", "điều kề", 0)]})()
    seen = {}
    kit.rerank = lambda q, c, k=30: seen.setdefault("c", c)
    r = GraphExpansionPipeline(kit, {"a": ["z"], "b": ["a"]}).retrieve("q")
    assert "z" in {rc.chunk.article_id for rc in seen["c"]} and r.trace["graph_added"] == 1
