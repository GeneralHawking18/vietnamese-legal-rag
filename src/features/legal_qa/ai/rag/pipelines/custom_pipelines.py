"""Các pipeline RAG P1–P9. Mỗi pipeline chỉ khác bản gốc ở một bước.

Cấu hình cố định: lấy CANDIDATES ứng viên trước khi rerank, trả FINAL chunk.
"""
from dataclasses import dataclass, field

from src.core.logging import logger
from src.features.legal_qa.ai.providers import prompts
from src.features.legal_qa.ai.providers.json_utils import parse_json_loose
from src.features.legal_qa.ai.rag.fusion.custom_rrf import rrf_fuse
from src.features.legal_qa.domain.entities import RetrievalResult, RetrievedChunk
from src.features.legal_qa.domain.exceptions import LLMProviderError
from src.features.legal_qa.domain.interfaces import (
    IEmbedder, ILLMProvider, IRagPipeline, IReranker, ISparseRetriever, IVectorStore,
)

import re as _re

REFUSAL = _re.compile(r"^\W*(tôi không thể|tôi xin lỗi|xin lỗi|tôi không nên|i can.?t|i cannot|i'm sorry)", _re.I)
CANDIDATES = 50
FINAL = 30  # đủ để tính Hit@10/MRR@10 ở mức điều sau khi gộp chunk


def call_llm(llm: ILLMProvider, prompt: str) -> tuple[str | None, bool]:
    """Gọi LLM; trả (văn bản, False) hoặc (None, True) nếu lỗi gọi (khác lỗi định dạng)."""
    try:
        return llm.complete(prompt, prompts.SYSTEM_VI), False
    except LLMProviderError as e:
        logger.warning(f"[LLM] lỗi gọi: {e}")
        return None, True


@dataclass
class SearchKit:
    """Bộ công cụ tìm kiếm dùng chung cho các pipeline.

    Attributes:
        sparse (ISparseRetriever): BM25.
        dense_store (IVectorStore): Kho vector.
        embedder (IEmbedder): Embedder.
        reranker (IReranker): Cross-encoder.
    """

    sparse: ISparseRetriever
    dense_store: IVectorStore
    embedder: IEmbedder
    reranker: IReranker

    def bm25(self, q: str, k: int = CANDIDATES) -> list[RetrievedChunk]:
        """Tìm BM25."""
        return self.sparse.search(q, k)

    def dense(self, q: str, k: int = CANDIDATES) -> list[RetrievedChunk]:
        """Tìm dense."""
        return self.dense_store.search(self.embedder.embed([q], is_query=True)[0], k)

    def hybrid(self, q: str, k: int = CANDIDATES) -> list[RetrievedChunk]:
        """BM25 + dense gộp RRF."""
        return rrf_fuse([self.bm25(q, k), self.dense(q, k)], top_k=k)

    def rerank(self, q: str, cands: list[RetrievedChunk], k: int = FINAL) -> list[RetrievedChunk]:
        """Rerank ứng viên bằng câu hỏi q."""
        return self.reranker.rerank(q, cands, k)


@dataclass
class SparsePipeline(IRagPipeline):
    """P1 — chỉ BM25 (pyvi)."""

    kit: SearchKit
    name: str = "P1_bm25"

    def retrieve(self, query: str) -> RetrievalResult:
        """BM25 top FINAL."""
        return RetrievalResult(self.kit.bm25(query, FINAL))


@dataclass
class DensePipeline(IRagPipeline):
    """P2 — chỉ dense bge-m3."""

    kit: SearchKit
    name: str = "P2_dense"

    def retrieve(self, query: str) -> RetrievalResult:
        """Dense top FINAL."""
        return RetrievalResult(self.kit.dense(query, FINAL))


@dataclass
class HybridPipeline(IRagPipeline):
    """P3 — BM25 + dense, RRF k=60."""

    kit: SearchKit
    name: str = "P3_hybrid"

    def retrieve(self, query: str) -> RetrievalResult:
        """Hybrid top FINAL."""
        return RetrievalResult(self.kit.hybrid(query)[:FINAL])


@dataclass
class RerankPipeline(IRagPipeline):
    """P4 — P3 + cross-encoder rerank 50 → FINAL."""

    kit: SearchKit
    name: str = "P4_hybrid_rerank"

    def retrieve(self, query: str) -> RetrievalResult:
        """Hybrid rồi rerank."""
        return RetrievalResult(self.kit.rerank(query, self.kit.hybrid(query)))


@dataclass
class ParentChildPipeline(IRagPipeline):
    """P5 — như P4 nhưng tìm trên chunk con 128 từ, trả về chunk cha (điều)."""

    child_kit: SearchKit
    name: str = "P5_parent_child"

    def retrieve(self, query: str) -> RetrievalResult:
        """Tìm trên chunk con; quy về điều ở bước chấm/trả lời."""
        return RetrievalResult(self.child_kit.rerank(query, self.child_kit.hybrid(query)))


@dataclass
class HydePipeline(IRagPipeline):
    """P6 — HyDE: LLM viết đoạn luật giả định, dense search bằng (câu hỏi + đoạn đó), rerank bằng câu gốc."""

    kit: SearchKit
    llm: ILLMProvider
    name: str = "P6_hyde"

    def retrieve(self, query: str) -> RetrievalResult:
        """HyDE; LLM lỗi thì dùng câu hỏi gốc."""
        try:
            raw = self.llm.complete(prompts.HYDE.format(q=query), prompts.SYSTEM_VI)
            fake = "\n".join(l for l in raw.replace("**", "").splitlines() if not l.lstrip().startswith(("*[", "[", "#")))
            refused = bool(REFUSAL.match(fake))
            if refused:
                fake = ""
        except LLMProviderError as e:
            logger.warning(f"[P6] HyDE lỗi, dùng câu gốc: {e}")
            fake, failed, refused = "", True, False
        else:
            failed = False
        cands = self.kit.dense(f"{query}\n{fake}".strip())
        return RetrievalResult(self.kit.rerank(query, cands), llm_calls=1,
                               trace={"hyde": fake[:500], "llm_failed": failed, "hyde_refused": refused})


@dataclass
class MultiQueryPipeline(IRagPipeline):
    """P7 — RAG-Fusion: câu gốc + 3 biến thể, hybrid từng câu, RRF, rerank bằng câu gốc."""

    kit: SearchKit
    llm: ILLMProvider
    name: str = "P7_multi_query"

    def retrieve(self, query: str) -> RetrievalResult:
        """Multi-query; JSON hỏng thì chỉ dùng câu gốc."""
        variants: list[str] = []
        raw, failed = call_llm(self.llm, prompts.MULTI_QUERY.format(q=query))
        try:
            out = parse_json_loose(raw) if raw is not None else []
            variants = [v for v in out if isinstance(v, str) and v.strip()][:3] if isinstance(out, list) else []
        except LLMProviderError as e:
            logger.warning(f"[P7] JSON lỗi: {e}")
        fused = rrf_fuse([self.kit.hybrid(q) for q in [query, *variants]], top_k=CANDIDATES)
        return RetrievalResult(self.kit.rerank(query, fused), llm_calls=1,
                               trace={"variants": variants, "llm_failed": failed})


@dataclass
class CorrectivePipeline(IRagPipeline):
    """P8 — Corrective RAG: P4 → LLM chấm top-5 → nếu không điều nào liên quan thì viết lại và tìm lại."""

    kit: SearchKit
    llm: ILLMProvider
    grade_top: int = 5
    name: str = "P8_corrective"

    def retrieve(self, query: str) -> RetrievalResult:
        """Đưa điều được LLM xác nhận lên đầu; nếu không có thì tìm lại."""
        first = self.kit.rerank(query, self.kit.hybrid(query))
        top = RetrievalResult(first).top_articles(self.grade_top)
        docs = "\n".join(f"[{a}] {next(rc.chunk.text for rc in first if rc.chunk.article_id == a)[:600]}" for a in top)
        raw, failed = call_llm(self.llm, prompts.CRAG_GRADE.format(q=query, docs=docs))
        try:
            if raw is None:
                raise LLMProviderError("không gọi được LLM")
            g = parse_json_loose(raw)
            relevant = [a for a in g.get("relevant", []) if a in top] if isinstance(g, dict) else []
            rewrite = g.get("rewrite") if isinstance(g, dict) else None
        except LLMProviderError as e:
            logger.warning(f"[P8] lỗi chấm: {e}")
            return RetrievalResult(first, llm_calls=1, trace={"graded": False, "llm_failed": failed})
        if relevant:
            boosted = [rc for rc in first if rc.chunk.article_id in relevant]
            rest = [rc for rc in first if rc.chunk.article_id not in relevant]
            return RetrievalResult(boosted + rest, llm_calls=1, trace={"relevant": relevant})
        if not rewrite:
            return RetrievalResult(first, llm_calls=1, trace={"relevant": []})
        fused = rrf_fuse([self.kit.hybrid(query), self.kit.hybrid(rewrite)], top_k=CANDIDATES)
        return RetrievalResult(self.kit.rerank(query, fused), llm_calls=1, trace={"rewrite": rewrite})


@dataclass
class AgenticRouterPipeline(IRagPipeline):
    """P9 — LLM chọn công cụ (bm25/dense/hybrid) + truy vấn; điểm rerank thấp thì thử lại bằng hybrid."""

    kit: SearchKit
    llm: ILLMProvider
    retry_below: float = 0.2
    name: str = "P9_agentic"

    def retrieve(self, query: str) -> RetrievalResult:
        """Định tuyến công cụ; JSON hỏng thì dùng hybrid."""
        tool, q2 = "hybrid", query
        raw, failed = call_llm(self.llm, prompts.ROUTER.format(q=query))
        try:
            if raw is None:
                raise LLMProviderError("không gọi được LLM")
            d = parse_json_loose(raw)
            if isinstance(d, dict) and d.get("tool") in ("bm25", "dense", "hybrid"):
                tool, q2 = d["tool"], (d.get("query") or query)
        except LLMProviderError as e:
            logger.warning(f"[P9] router lỗi, dùng hybrid: {e}")
        cands = getattr(self.kit, tool)(q2)
        ranked = self.kit.rerank(query, cands)
        trace = {"tool": tool, "query": q2, "retried": False, "llm_failed": failed}
        if (not ranked or ranked[0].score < self.retry_below) and (tool, q2) != ("hybrid", query):
            fused = rrf_fuse([cands, self.kit.hybrid(query)], top_k=CANDIDATES)
            ranked, trace["retried"] = self.kit.rerank(query, fused), True
        return RetrievalResult(ranked, llm_calls=1, trace=trace)


@dataclass
class GraphExpansionPipeline(IRagPipeline):
    """P10 — GraphRAG trên đồ thị trích dẫn: hybrid → lấy điều hạt giống → thêm điều kề trên đồ thị → rerank.

    Attributes:
        kit (SearchKit): Bộ tìm kiếm (sparse phải có thuộc tính `chunks`).
        graph (dict[str, list[str]]): Mã điều → điều kề.
        seeds (int): Số điều hạt giống lấy từ hybrid.
        max_neighbors (int): Số điều kề tối đa được thêm.
        chunks_per_article (int): Số chunk tối đa của mỗi điều kề.
    """

    kit: SearchKit
    graph: dict
    seeds: int = 10
    max_neighbors: int = 30
    chunks_per_article: int = 3
    name: str = "P10_graph"
    _by_article: dict = field(default_factory=dict, repr=False)

    def chunks_of(self, article_id: str) -> list[RetrievedChunk]:
        """Chunk của một điều (lập chỉ mục lười từ danh sách chunk của BM25)."""
        if not self._by_article:
            for c in self.kit.sparse.chunks:
                self._by_article.setdefault(c.article_id, []).append(c)
        return [RetrievedChunk(c, 0.0) for c in self._by_article.get(article_id, [])[: self.chunks_per_article]]

    def retrieve(self, query: str) -> RetrievalResult:
        """Mở rộng ứng viên theo đồ thị rồi để reranker quyết định."""
        cands = self.kit.hybrid(query)
        seeds = RetrievalResult(cands).top_articles(self.seeds)
        have = {rc.chunk.article_id for rc in cands}
        added: list[str] = []
        for s in seeds:
            for nb in self.graph.get(s, []):
                if nb not in have and nb not in added:
                    added.append(nb)
            if len(added) >= self.max_neighbors:
                break
        added = added[: self.max_neighbors]
        extra = [rc for a in added for rc in self.chunks_of(a)]
        return RetrievalResult(self.kit.rerank(query, cands + extra), trace={"graph_added": len(added)})


@dataclass
class CustomPipelineRegistry:
    """Danh bạ pipeline theo tên (hiện thực IPipelineRegistry)."""

    pipelines: dict = field(default_factory=dict)

    def get(self, name: str) -> IRagPipeline:
        """Lấy pipeline; sai tên raise PipelineNotFoundError."""
        from src.features.legal_qa.domain.exceptions import PipelineNotFoundError

        if name not in self.pipelines:
            raise PipelineNotFoundError(name)
        return self.pipelines[name]

    def names(self) -> list[str]:
        """Danh sách tên."""
        return list(self.pipelines)
