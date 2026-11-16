"""Xuất kết quả benchmark ra JSON {rows, meta} cho dashboard. Chạy: uv run python scripts/export_dashboard.py"""
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.core.config import settings  # noqa: E402
from src.features.evaluation.application.use_cases.build_report import BuildReportUseCase  # noqa: E402
from src.features.evaluation.domain.metrics import hit_at_k  # noqa: E402
from src.features.evaluation.infrastructure.jsonl_result_store import JsonlResultStore  # noqa: E402
from src.features.evaluation.presentation.cli import (  # noqa: E402
    ALL, CHUNK_ROWS, FULL_PAIRS, SUB_PAIRS, SUBSET_N, _subset, _test_set,
)

OUT = settings.REPORTS_DIR / "dashboard"
OUT.mkdir(parents=True, exist_ok=True)
CODE = Path(__file__).read_text(encoding="utf-8")
GROUP = {"P1_bm25": "Không gọi LLM", "P2_dense": "Không gọi LLM", "P3_hybrid": "Không gọi LLM",
         "P4_hybrid_rerank": "Không gọi LLM", "P5_parent_child": "Không gọi LLM", "P6_hyde": "Gọi LLM",
         "P7_multi_query": "Gọi LLM", "P8_corrective": "Gọi LLM", "P9_agentic": "Gọi LLM", "P10_graph": "Không gọi LLM"}
LABEL = {"P1_bm25": "P1 BM25", "P2_dense": "P2 Dense", "P3_hybrid": "P3 Hybrid RRF", "P4_hybrid_rerank": "P4 Hybrid + rerank",
         "P5_parent_child": "P5 Parent–child", "P6_hyde": "P6 HyDE", "P7_multi_query": "P7 Multi-query",
         "P8_corrective": "P8 Corrective", "P9_agentic": "P9 Agentic router", "P10_graph": "P10 GraphRAG trích dẫn",
         "C_whole_hybrid": "Nguyên điều · hybrid", "C_fixed256_hybrid": "Cửa sổ 256 từ · hybrid",
         "C_whole_rerank": "Nguyên điều · rerank", "C_fixed256_rerank": "Cửa sổ 256 từ · rerank"}


def dump(name: str, rows: list[dict], inputs: str) -> None:
    meta = [{"label": "export_dashboard.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "Input", "value": inputs}, {"label": "Xuất lúc", "value": datetime.now().isoformat(timespec="seconds")}]
    (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}, ensure_ascii=False), encoding="utf-8")


queries, qrels = _test_set()
sub = set(_subset(list(queries), SUBSET_N))
bench, answers = JsonlResultStore(settings.REPORTS_DIR / "bench"), JsonlResultStore(settings.REPORTS_DIR / "answers")
rp = BuildReportUseCase(bench, answers)


def label(rows):
    for r in rows:
        for old, new in (("LLM/câu", "llm_per_q"), ("citations_dropped/câu", "dropped_per_q")):
            if old in r:
                r[new] = r.pop(old)
        r["label"] = LABEL.get(r["pipeline"], r["pipeline"])
        r["group"] = GROUP.get(r["pipeline"], "Chunking")
    return rows


dump("retrieval_full", label(rp.retrieval_rows(ALL, qrels, set(queries))), "reports/bench/*.jsonl, qrels_test (788 câu)")
dump("retrieval_subset", label(rp.retrieval_rows(ALL, qrels, sub)), f"reports/bench/*.jsonl, reports/subset_{SUBSET_N}.json")
chunk = label([r for r in rp.retrieval_rows(CHUNK_ROWS, qrels, set(queries))])
for r in chunk:
    r["chunking"] = {"P3_hybrid": "Theo điều → khoản", "P4_hybrid_rerank": "Theo điều → khoản"}.get(r["pipeline"],
                     "Nguyên điều" if "whole" in r["pipeline"] else "Cửa sổ 256 từ")
    r["stage"] = "rerank" if r["pipeline"].endswith("rerank") else "hybrid"
dump("chunking", chunk, "reports/bench/{P3,P4,C_*}.jsonl")

sig = []
for scope, pairs, ids in (("788 câu", FULL_PAIRS, set(queries)), ("150 câu", SUB_PAIRS, sub)):
    for r in rp.significance_rows(pairs, qrels, ids):
        if scope == "788 câu" and r["n"] < 0.95 * len(queries):
            continue  # cặp chưa chạy đủ 788 câu thì chỉ báo ở phạm vi 150 câu
        lo, hi = (float(x) for x in r["CI95"].strip("[]").split(","))
        a, b = r["so sánh"].split(" → ")
        sig.append({"scope": scope, "comparison": f"{LABEL[a]} → {LABEL[b]}", "n": r["n"], "delta": r["ΔMRR@10"],
                    "ci_low": lo, "ci_high": hi, "p": r["p"], "significant": r["p"] < 0.05})
dump("significance", sig, "paired bootstrap 10.000 lần trên MRR@10 từng câu, seed 42")

ans = label(rp.answer_rows(ALL))
dump("answers", ans, "reports/answers/*.jsonl (50 câu đầu của tập con 150)")

get = lambda p: {r["qid"]: r["ranked"] for r in bench.rows(p)}
bm, de, hy, rr = get("P1_bm25"), get("P2_dense"), get("P3_hybrid"), get("P4_hybrid_rerank")
qs = sorted(bm.keys() & de.keys() & hy.keys() & rr.keys())
c = Counter((hit_at_k(bm[q], qrels[q], 10) > 0, hit_at_k(de[q], qrels[q], 10) > 0) for q in qs)
rank = lambda ranked, g: next((i for i, x in enumerate(ranked, 1) if x in g), 99)
moves = Counter((rank(rr[q], qrels[q]) < rank(hy[q], qrels[q])) - (rank(rr[q], qrels[q]) > rank(hy[q], qrels[q])) for q in qs)
miss1 = [q for q in qs if not hit_at_k(rr[q], qrels[q], 1)]
same_doc = sum(1 for q in miss1 if rr[q] and rr[q][0].rsplit("+", 1)[0] in {g.rsplit("+", 1)[0] for g in qrels[q]})
in10 = sum(1 for q in miss1 if hit_at_k(rr[q], qrels[q], 10))
errs = [
    {"panel": "Hit@10: BM25 và Dense", "category": "Cả hai trúng", "count": c[(True, True)]},
    {"panel": "Hit@10: BM25 và Dense", "category": "Chỉ Dense trúng", "count": c[(False, True)]},
    {"panel": "Hit@10: BM25 và Dense", "category": "Chỉ BM25 trúng", "count": c[(True, False)]},
    {"panel": "Hit@10: BM25 và Dense", "category": "Cả hai trượt", "count": c[(False, False)]},
    {"panel": "Rerank P3 → P4", "category": "Điều đúng lên hạng", "count": moves[1]},
    {"panel": "Rerank P3 → P4", "category": "Giữ nguyên", "count": moves[0]},
    {"panel": "Rerank P3 → P4", "category": "Điều đúng xuống hạng", "count": moves[-1]},
    {"panel": "P4 sai hạng 1", "category": "Đúng văn bản, sai điều", "count": same_doc},
    {"panel": "P4 sai hạng 1", "category": "Khác văn bản", "count": len(miss1) - same_doc},
    {"panel": "P4 sai hạng 1", "category": "Điều đúng vẫn trong top 10", "count": in10},
]
dump("errors", errs, f"reports/bench/P1,P2,P3,P4 trên {len(qs)} câu test")

status = []
for p in ALL:
    done_full = len(bench.done(p))
    status.append({"pipeline": p, "label": LABEL[p], "retrieval_done": done_full,
                   "retrieval_total": len(queries) if GROUP[p] == "Không gọi LLM" else SUBSET_N,
                   "answers_done": len(answers.done(p))})
dump("status", status, "đếm dòng trong reports/bench và reports/answers")
print("ok", [f.name for f in OUT.iterdir()])
