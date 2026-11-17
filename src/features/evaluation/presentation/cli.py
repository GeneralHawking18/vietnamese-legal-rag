"""CLI: ingest, bench, answer-eval, report, ask."""
import csv
import json
import random
from pathlib import Path

import typer

from src.core.config import settings
from src.features.evaluation.application.use_cases.build_report import BuildReportUseCase
from src.features.evaluation.application.use_cases.run_answer_eval import AnswerEvalCommand, RunAnswerEvalUseCase
from src.features.evaluation.application.use_cases.run_retrieval_benchmark import BenchCommand, RunRetrievalBenchmarkUseCase
from src.features.evaluation.infrastructure.jsonl_result_store import JsonlResultStore
from src.features.legal_qa.ai.rag.loaders.custom_zalo_loader import load_qrels, load_queries
from src.features.legal_qa.application.use_cases.answer_question import RetrieveCommand
from src.features.legal_qa.application.use_cases.ingest_corpus import IngestCommand
from src.features.legal_qa.presentation.di_container import LegalQAContainer

app = typer.Typer(no_args_is_help=True)
ALL = ["P1_bm25", "P2_dense", "P3_hybrid", "P4_hybrid_rerank", "P5_parent_child",
       "P6_hyde", "P7_multi_query", "P8_corrective", "P9_agentic", "P10_graph"]
FULL_PAIRS = [("P1_bm25", "P2_dense"), ("P2_dense", "P3_hybrid"), ("P3_hybrid", "P4_hybrid_rerank"),
              ("P4_hybrid_rerank", "P5_parent_child"), ("P2_dense", "P6_hyde"), ("P4_hybrid_rerank", "P6_hyde"), ("P4_hybrid_rerank", "P7_multi_query"),
              ("P4_hybrid_rerank", "P8_corrective"), ("P4_hybrid_rerank", "P9_agentic"), ("P4_hybrid_rerank", "P10_graph"),
              ("P3_hybrid", "C_fixed256_hybrid"), ("P4_hybrid_rerank", "C_fixed256_rerank"), ("P4_hybrid_rerank", "C_whole_rerank")]
SUB_PAIRS = [("P4_hybrid_rerank", p) for p in ["P5_parent_child", "P6_hyde", "P7_multi_query", "P8_corrective", "P9_agentic", "P10_graph"]]
CHUNK_ROWS = ["P3_hybrid", "C_whole_hybrid", "C_fixed256_hybrid", "P4_hybrid_rerank", "C_whole_rerank", "C_fixed256_rerank"]
SEED, SUBSET_N, ANSWER_N, MANUAL_N = 42, 150, 50, 30


@app.callback()
def main() -> None:
    """Chatbot pháp luật — công cụ dòng lệnh."""


def _test_set() -> tuple[dict[str, str], dict[str, set[str]]]:
    qrels = load_qrels(settings.DATA_DIR / "qrels_test.jsonl")
    queries = load_queries(settings.DATA_DIR / "queries.jsonl")
    return {q: queries[q] for q in sorted(qrels)}, qrels


def _subset(ids: list[str], n: int) -> list[str]:
    """Tập con cố định (seed 42), lưu ra file để tái lập."""
    path = settings.REPORTS_DIR / f"subset_{n}.json"
    if path.exists():
        return json.loads(path.read_text())
    sub = random.Random(SEED).sample(sorted(ids), n)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sub))
    return sub


def _names(pipelines: str) -> list[str]:
    return ALL if pipelines == "all" else [p.strip() for p in pipelines.split(",")]


@app.command()
def ingest(limit: int = typer.Option(None, help="Chỉ nạp n điều đầu")) -> None:
    """Nạp kho Zalo vào Postgres + BM25."""
    print(LegalQAContainer().ingest_use_case().execute(IngestCommand(settings.DATA_DIR / "corpus.jsonl", limit)))


@app.command()
def bench(pipelines: str = "all", subset: int = typer.Option(0, help="0 = cả 788 câu test"),
          workers: int = 1) -> None:
    """Benchmark truy hồi; chạy lại sẽ tiếp tục từ chỗ dừng."""
    queries, _ = _test_set()
    if subset:
        queries = {q: queries[q] for q in _subset(list(queries), subset)}
    c = LegalQAContainer()
    uc = RunRetrievalBenchmarkUseCase(c.retrieve_use_case(), JsonlResultStore(settings.REPORTS_DIR / "bench"))
    print(uc.execute(BenchCommand(_names(pipelines), queries, workers)))


@app.command("answer-eval")
def answer_eval(pipelines: str = "P2_dense,P4_hybrid_rerank,P7_multi_query,P8_corrective",
                n: int = ANSWER_N, workers: int = 4, ragas: bool = True) -> None:
    """Sinh câu trả lời và chấm (RAGAS + chỉ số trích dẫn) trên n câu đầu của tập con."""
    queries, qrels = _test_set()
    ids = _subset(list(queries), SUBSET_N)[:n]
    c = LegalQAContainer()
    judge = None
    if ragas:
        from src.features.evaluation.ai.ragas_judge import RagasJudge

        judge = RagasJudge(c.llm(), c.embedder())
    uc = RunAnswerEvalUseCase(c.answer_use_case(), c.article_repo(), judge, JsonlResultStore(settings.REPORTS_DIR / "answers"))
    print(uc.execute(AnswerEvalCommand(_names(pipelines), {q: queries[q] for q in ids}, qrels, workers, ragas)))


@app.command()
def report() -> None:
    """Ghi reports/summary.md, các CSV và manual_review.csv."""
    queries, qrels = _test_set()
    rp = BuildReportUseCase(JsonlResultStore(settings.REPORTS_DIR / "bench"), JsonlResultStore(settings.REPORTS_DIR / "answers"))
    full = rp.retrieval_rows(ALL, qrels, set(queries))
    sub = rp.retrieval_rows(ALL, qrels, set(_subset(list(queries), SUBSET_N)))
    ans = rp.answer_rows(ALL)
    out = settings.REPORTS_DIR
    for rows, name in ((full, "retrieval_full"), (sub, "retrieval_subset150"), (ans, "answers")):
        rp.write_csv(rows, out / f"{name}.csv")
    md = [f"# Kết quả so sánh RAG — Zalo Legal 2021 (test)\n",
          f"LLM: `{settings.LLM_PROVIDER}:{settings.LLM_MODEL}` · embed `{settings.EMBED_MODEL}` · rerank `{settings.RERANK_MODEL}`\n",
          f"\n## Truy hồi — toàn bộ {len(queries)} câu test (chỉ pipeline đã chạy đủ)\n", rp.to_markdown([r for r in full if r['n'] >= 0.95 * len(queries)]),
          f"\n## Truy hồi — tập con {SUBSET_N} câu (seed {SEED}), so được mọi pipeline (cột n = số câu đã có kết quả)\n", rp.to_markdown(sub),
          "\n## Kiểm định chênh lệch MRR@10 (paired bootstrap 10.000 lần, seed 42)\n",
          "Toàn bộ 788 câu:\n\n", rp.to_markdown([r for r in rp.significance_rows(FULL_PAIRS, qrels, set(queries)) if r["n"] >= 0.95 * len(queries)]),
          "\nTập con 150 câu (so các pipeline gọi LLM với P4):\n\n",
          rp.to_markdown(rp.significance_rows(SUB_PAIRS, qrels, set(_subset(list(queries), SUBSET_N)))),
          "\n## Thí nghiệm chunking (788 câu) — cấu trúc điều→khoản (P3/P4) vs nguyên điều vs cửa sổ 256 từ\n",
          rp.to_markdown([r for r in rp.retrieval_rows(CHUNK_ROWS, qrels, set(queries)) if r["n"] >= 0.95 * len(queries)]),
          f"\n## Câu trả lời — {ANSWER_N} câu đầu của tập con\n", rp.to_markdown(ans)]
    (out / "summary.md").write_text("".join(md), encoding="utf-8")
    store = JsonlResultStore(out / "answers")
    rows = [r for r in store.rows("P4_hybrid_rerank") if not r["refused"]][:MANUAL_N]
    with open(out / "manual_review.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["qid", "question", "answer", "citations", "faithfulness_ragas", "relevancy_ragas",
                    "nguoi_cham_bam_can_cu(0/1)", "nguoi_cham_dung_y(0/1)", "ghi_chu"])
        for r in rows:
            w.writerow([r["qid"], r["question"], r["answer"], "; ".join(c["article_id"] for c in r["citations"]),
                        r["faithfulness"], r["answer_relevancy"], "", "", ""])
    print((out / "summary.md").read_text(encoding="utf-8"))


@app.command("build-graph")
def build_graph() -> None:
    """Dựng đồ thị trích dẫn giữa các điều luật (regex, không gọi LLM)."""
    from collections import Counter

    from src.features.legal_qa.ai.rag.graph.custom_citation_graph import build_citation_graph, save_graph
    from src.features.legal_qa.ai.rag.loaders.custom_zalo_loader import load_corpus

    g = build_citation_graph(load_corpus(settings.DATA_DIR / "corpus.jsonl"))
    save_graph(g, settings.ARTIFACTS_DIR / "citation_graph.json")
    deg = Counter(len(v) for v in g.values())
    print({"nodes_with_edges": len(g), "edges": sum(len(v) for v in g.values()) // 2,
           "max_degree": max(deg) if deg else 0})


@app.command()
def analyze(best: str = "P4_hybrid_rerank") -> None:
    """Ghi reports/error_analysis.md."""
    from src.features.evaluation.application.use_cases.analyze_errors import AnalyzeErrorsUseCase

    queries, qrels = _test_set()
    md = AnalyzeErrorsUseCase(JsonlResultStore(settings.REPORTS_DIR / "bench"), LegalQAContainer().article_repo()).execute(
        qrels, queries, best)
    (settings.REPORTS_DIR / "error_analysis.md").write_text(md, encoding="utf-8")
    print(md)


ABLATIONS = {"whole": ("chunks_whole", None), "fixed256": ("chunks_fixed256", (256, 50))}


@app.command("chunk-ablation")
def chunk_ablation(variants: str = "whole,fixed256") -> None:
    """So sánh cách chia chunk: nguyên điều / cửa sổ cố định 256 từ, chạy hybrid và hybrid+rerank trên 788 câu.

    Bản chuẩn (theo cấu trúc điều → khoản) chính là P3/P4.
    """
    from src.features.legal_qa.ai.rag.chunkers.custom_article_chunker import WindowChunker
    from src.features.legal_qa.ai.rag.indexers.custom_corpus_indexer import CorpusIndexer
    from src.features.legal_qa.ai.rag.loaders.custom_zalo_loader import load_corpus
    from src.features.legal_qa.ai.rag.pipelines import custom_pipelines as P
    from src.features.legal_qa.ai.rag.retrievers.bm25s_retriever import Bm25sRetriever
    from src.features.legal_qa.application.use_cases.answer_question import RetrieveUseCase
    from src.features.legal_qa.domain.entities import Chunk
    from src.features.legal_qa.domain.interfaces import IChunker
    from src.features.legal_qa.infrastructure.repositories.pgvector_store import PgVectorStore

    class WholeChunker(IChunker):
        """Nguyên điều = 1 chunk (model tự cắt ở 512 token)."""

        def split(self, a):
            return [Chunk(f"{a.id}#w", a.id, f"{a.title}\n{a.text}", 0)]

    c = LegalQAContainer()
    queries, _ = _test_set()
    articles = list(load_corpus(settings.DATA_DIR / "corpus.jsonl"))
    regs = {}
    for v in _names(variants):
        table, win = ABLATIONS[v]
        chunker = WholeChunker() if win is None else WindowChunker(*win)
        store = PgVectorStore(c.pool(), table)
        bm25_dir = settings.ARTIFACTS_DIR / f"bm25_{table}"
        if not (bm25_dir / "chunks.jsonl").exists():
            CorpusIndexer(chunker, c.embedder(), store, Bm25sRetriever(bm25_dir)).run(articles)
        kit = P.SearchKit(Bm25sRetriever(bm25_dir).load(), store, c.embedder(), c.reranker())
        regs[f"C_{v}_hybrid"] = P.HybridPipeline(kit, name=f"C_{v}_hybrid")
        regs[f"C_{v}_rerank"] = P.RerankPipeline(kit, name=f"C_{v}_rerank")
    uc = RunRetrievalBenchmarkUseCase(RetrieveUseCase(P.CustomPipelineRegistry(regs)),
                                      JsonlResultStore(settings.REPORTS_DIR / "bench"))
    print(uc.execute(BenchCommand(list(regs), queries)))


@app.command()
def ask(question: str, pipeline: str = "P4_hybrid_rerank") -> None:
    """Hỏi nhanh từ dòng lệnh."""
    a = LegalQAContainer().answer_use_case().execute(RetrieveCommand(question, pipeline))
    print(a.text, "\n", [c.article_id for c in a.citations], "refused" if a.refused else "")


if __name__ == "__main__":
    app()
