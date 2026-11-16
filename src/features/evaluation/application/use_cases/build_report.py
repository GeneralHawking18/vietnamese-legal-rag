"""Use case tổng hợp báo cáo so sánh."""
import csv
import statistics as st
from dataclasses import dataclass
from pathlib import Path

from src.features.evaluation.domain.metrics import hit_at_k, mrr_at_k, ndcg_at_k, percentile, recall_at_k
from src.features.evaluation.domain.significance import paired_bootstrap


def _mean(xs: list) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(st.mean(xs), 4) if xs else None


@dataclass
class BuildReportUseCase:
    """Tính chỉ số từ kết quả JSONL và ghi summary.md + CSV.

    Attributes:
        bench_store: JsonlResultStore của benchmark truy hồi.
        answer_store: JsonlResultStore của đánh giá câu trả lời.
    """

    bench_store: object
    answer_store: object

    def retrieval_rows(self, pipelines: list[str], qrels: dict[str, set[str]], qids: set[str]) -> list[dict]:
        """Bảng chỉ số truy hồi trên tập qids."""
        out = []
        for p in pipelines:
            rows = [r for r in self.bench_store.rows(p) if r["qid"] in qids]
            if not rows:
                continue
            m = lambda f, k: round(st.mean(f(r["ranked"], qrels[r["qid"]], k) for r in rows), 4)
            lat = [r["latency_ms"] for r in rows]
            out.append({"pipeline": p, "n": len(rows), "Hit@1": m(hit_at_k, 1), "Hit@5": m(hit_at_k, 5),
                        "Hit@10": m(hit_at_k, 10), "MRR@10": m(mrr_at_k, 10), "nDCG@10": m(ndcg_at_k, 10),
                        "Recall@5": m(recall_at_k, 5), "p50_ms": round(percentile(lat, 50)),
                        "p95_ms": round(percentile(lat, 95)), "LLM/câu": round(st.mean(r["llm_calls"] for r in rows), 2)})
        return out

    def significance_rows(self, pairs: list[tuple[str, str]], qrels: dict[str, set[str]], qids: set[str]) -> list[dict]:
        """Paired bootstrap MRR@10 cho từng cặp (A → B) trên các câu cả hai đều có."""
        out = []
        for a, b in pairs:
            ra = {r["qid"]: r["ranked"] for r in self.bench_store.rows(a) if r["qid"] in qids}
            rb = {r["qid"]: r["ranked"] for r in self.bench_store.rows(b) if r["qid"] in qids}
            common = sorted(ra.keys() & rb.keys())
            if len(common) < 30:
                continue
            res = paired_bootstrap([mrr_at_k(ra[q], qrels[q], 10) for q in common],
                                   [mrr_at_k(rb[q], qrels[q], 10) for q in common])
            out.append({"so sánh": f"{a} → {b}", "n": len(common), "ΔMRR@10": round(res["delta"], 4),
                        "CI95": f"[{res['ci_low']:+.3f}, {res['ci_high']:+.3f}]", "p": round(res["p"], 4),
                        "kết luận": "khác biệt có ý nghĩa" if res["p"] < 0.05 else "chưa đủ bằng chứng"})
        return out

    def answer_rows(self, pipelines: list[str]) -> list[dict]:
        """Bảng chỉ số câu trả lời."""
        out = []
        for p in pipelines:
            rows = self.answer_store.rows(p)
            if not rows:
                continue
            n = len(rows)
            out.append({"pipeline": p, "n": n,
                        "n_ragas": sum(r["faithfulness"] is not None for r in rows),
                        "faithfulness": _mean([r["faithfulness"] for r in rows]),
                        "answer_relevancy": _mean([r["answer_relevancy"] for r in rows]),
                        "gold_in_context": round(sum(r["gold_in_context"] for r in rows) / n, 3),
                        "gold_cited": round(sum(r["gold_cited"] for r in rows) / n, 3),
                        "refusal_rate": round(sum(r["refused"] for r in rows) / n, 3),
                        "citations_dropped/câu": round(sum(r["dropped_citations"] for r in rows) / n, 3),
                        "LLM/câu": round(st.mean(r["llm_calls"] for r in rows), 2),
                        "p50_ms": round(percentile([r["latency_ms"] for r in rows], 50))})
        return out

    @staticmethod
    def to_markdown(rows: list[dict]) -> str:
        """Bảng Markdown, in đậm giá trị tốt nhất của các cột chỉ số chất lượng."""
        if not rows:
            return "_(chưa có dữ liệu)_\n"
        cols = list(rows[0])
        higher = {"Hit@1", "Hit@5", "Hit@10", "MRR@10", "nDCG@10", "Recall@5", "faithfulness",
                  "answer_relevancy", "gold_in_context", "gold_cited"}
        best = {c: max((r[c] for r in rows if r[c] is not None), default=None) for c in cols if c in higher}
        fmt = lambda c, v: f"**{v}**" if c in best and v is not None and v == best[c] else ("–" if v is None else str(v))
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        lines += ["| " + " | ".join(fmt(c, r[c]) for c in cols) + " |" for r in rows]
        return "\n".join(lines) + "\n"

    @staticmethod
    def write_csv(rows: list[dict], path: Path) -> None:
        """Ghi CSV."""
        if rows:
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader(); w.writerows(rows)
