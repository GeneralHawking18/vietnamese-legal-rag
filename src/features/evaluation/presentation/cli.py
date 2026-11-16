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
       "P6_hyde", "P7_multi_query", "P8_corrective", "P9_agentic"]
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


@app.command()
def ask(question: str, pipeline: str = "P4_hybrid_rerank") -> None:
    """Hỏi nhanh từ dòng lệnh."""
    a = LegalQAContainer().answer_use_case().execute(RetrieveCommand(question, pipeline))
    print(a.text, "\n", [c.article_id for c in a.citations], "refused" if a.refused else "")


if __name__ == "__main__":
    app()
