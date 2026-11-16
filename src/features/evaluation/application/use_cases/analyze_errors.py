"""Use case phân tích lỗi truy hồi: bổ trợ BM25/dense, tác động rerank, kiểu lỗi của pipeline tốt nhất."""
from collections import Counter
from dataclasses import dataclass

from src.features.evaluation.domain.metrics import hit_at_k


def _rank(ranked: list[str], gold: set[str]) -> int | None:
    return next((i for i, r in enumerate(ranked, 1) if r in gold), None)


@dataclass
class AnalyzeErrorsUseCase:
    """Sinh báo cáo Markdown phân tích lỗi.

    Attributes:
        bench_store: JsonlResultStore benchmark.
        articles: IArticleRepository (để lấy tiêu đề điều).
    """

    bench_store: object
    articles: object

    def execute(self, qrels: dict[str, set[str]], queries: dict[str, str], best: str = "P4_hybrid_rerank",
                samples: int = 15) -> str:
        """Trả nội dung Markdown."""
        get = lambda p: {r["qid"]: r["ranked"] for r in self.bench_store.rows(p)}
        bm, de, hy, rr = get("P1_bm25"), get("P2_dense"), get("P3_hybrid"), get(best)
        qs = sorted(bm.keys() & de.keys() & hy.keys() & rr.keys())
        md = [f"# Phân tích lỗi truy hồi ({len(qs)} câu test)\n"]

        c = Counter((hit_at_k(bm[q], qrels[q], 10) > 0, hit_at_k(de[q], qrels[q], 10) > 0) for q in qs)
        md += ["\n## BM25 và dense bổ trợ nhau thế nào (Hit@10)\n",
               "| | số câu |\n|---|---|\n",
               f"| cả hai trúng | {c[(True, True)]} |\n| chỉ BM25 trúng | {c[(True, False)]} |\n",
               f"| chỉ dense trúng | {c[(False, True)]} |\n| cả hai trượt | {c[(False, False)]} |\n"]

        better = worse = same = 0
        for q in qs:
            a, b = _rank(hy[q], qrels[q]) or 99, _rank(rr[q], qrels[q]) or 99
            better += b < a; worse += b > a; same += a == b
        md += [f"\n## Tác động của rerank (P3 → {best}): hạng điều đúng\n",
               f"- Lên hạng: **{better}** câu · xuống hạng: **{worse}** câu · giữ nguyên: {same} câu\n"]

        miss1 = [q for q in qs if not hit_at_k(rr[q], qrels[q], 1)]
        top1 = {q: rr[q][0] for q in miss1 if rr[q]}
        ids = {i for q in miss1 for i in qrels[q]} | set(top1.values())
        art = {a.id: a for a in self.articles.get_many(sorted(ids))}
        same_doc = sum(1 for q in miss1 if q in top1 and top1[q].rsplit("+", 1)[0] in {g.rsplit("+", 1)[0] for g in qrels[q]})
        in10 = sum(1 for q in miss1 if hit_at_k(rr[q], qrels[q], 10))
        md += [f"\n## Kiểu lỗi của {best} khi hạng 1 sai ({len(miss1)} câu)\n",
               f"- Điều hạng 1 **cùng văn bản** với điều đúng (đúng văn bản, sai điều): **{same_doc}**\n",
               f"- Khác văn bản: {len(miss1) - same_doc}\n",
               f"- Điều đúng vẫn nằm trong top 10 (LLM vẫn có thể đọc được nếu đưa top 5–10): {in10}\n",
               f"\n### {samples} ví dụ\n\n| câu hỏi | điều đúng | hạng | hạng 1 của hệ thống |\n|---|---|---|---|\n"]
        for q in miss1[:samples]:
            g = sorted(qrels[q])[0]
            md.append(f"| {queries[q]} | `{g}` {art[g].title if g in art else ''} | {_rank(rr[q], qrels[q]) or '>10'} | "
                      f"`{top1.get(q, '')}` {art[top1[q]].title if top1.get(q) in art else ''} |\n")
        return "".join(md)
