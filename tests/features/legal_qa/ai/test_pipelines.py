from unittest.mock import MagicMock
import pytest
from src.features.legal_qa.ai.rag.pipelines.custom_pipelines import (
    AgenticRouterPipeline, CorrectivePipeline, CustomPipelineRegistry, HydePipeline, MultiQueryPipeline, SearchKit,
)
from src.features.legal_qa.domain.entities import Chunk, RetrievedChunk
from src.features.legal_qa.domain.exceptions import LLMProviderError, PipelineNotFoundError


def rc(a, s=0.9):
    return RetrievedChunk(Chunk(f"{a}#0", a, f"text {a}", 0), s)


class FakeKit(SearchKit):
    def __init__(self):
        self.queries = []
    def bm25(self, q, k=50): self.queries.append(("bm25", q)); return [rc("b"), rc("a")]
    def dense(self, q, k=50): self.queries.append(("dense", q)); return [rc("a"), rc("c")]
    def hybrid(self, q, k=50): self.queries.append(("hybrid", q)); return [rc("a"), rc("b"), rc("c")]
    def rerank(self, q, c, k=30): return list(c)


def llm(out=None, exc=None):
    m = MagicMock()
    m.complete.side_effect = exc if exc else None
    m.complete.return_value = out
    return m


def test_multi_query_should_call_llm_once_and_search_4_queries():
    kit = FakeKit()
    r = MultiQueryPipeline(kit, llm('["q1","q2","q3"]')).retrieve("gốc")
    assert r.llm_calls == 1 and [q for _, q in kit.queries] == ["gốc", "q1", "q2", "q3"]


def test_hyde_when_llm_fails_should_fallback_to_query():
    kit = FakeKit()
    r = HydePipeline(kit, llm(exc=LLMProviderError("x"))).retrieve("gốc")
    assert r.llm_calls == 1 and kit.queries == [("dense", "gốc")] and r.chunks


def test_router_when_json_broken_should_use_hybrid():
    kit = FakeKit()
    r = AgenticRouterPipeline(kit, llm("không phải json")).retrieve("gốc")
    assert r.trace["tool"] == "hybrid" and kit.queries[0] == ("hybrid", "gốc")


def test_router_when_bm25_chosen_uses_bm25_query():
    kit = FakeKit()
    r = AgenticRouterPipeline(kit, llm('{"tool":"bm25","query":"nghị định 100"}')).retrieve("gốc")
    assert kit.queries[0] == ("bm25", "nghị định 100") and r.top_articles(1) == ["b"]


def test_corrective_when_relevant_found_should_boost_it():
    r = CorrectivePipeline(FakeKit(), llm('{"relevant":["c"],"rewrite":null}')).retrieve("q")
    assert r.top_articles(3) == ["c", "a", "b"]


def test_corrective_when_none_relevant_should_research_with_rewrite():
    kit = FakeKit()
    CorrectivePipeline(kit, llm('{"relevant":[],"rewrite":"viết lại"}')).retrieve("q")
    assert ("hybrid", "viết lại") in kit.queries


def test_registry_unknown_name_raises():
    with pytest.raises(PipelineNotFoundError):
        CustomPipelineRegistry({}).get("P0")


def test_llm_call_failure_is_flagged_in_trace():
    for P in (HydePipeline, MultiQueryPipeline, CorrectivePipeline, AgenticRouterPipeline):
        assert P(FakeKit(), llm(exc=LLMProviderError("rate limit"))).retrieve("q").trace["llm_failed"] is True


def test_json_parse_failure_is_not_flagged_as_llm_failure():
    assert AgenticRouterPipeline(FakeKit(), llm("rác")).retrieve("q").trace["llm_failed"] is False


def test_hyde_when_model_refuses_should_search_with_query_only_and_flag():
    kit = FakeKit()
    r = HydePipeline(kit, llm("Tôi không thể soạn đoạn văn mang dạng điều luật...")).retrieve("gốc")
    assert kit.queries == [("dense", "gốc")] and r.trace["hyde_refused"] is True and r.trace["llm_failed"] is False
