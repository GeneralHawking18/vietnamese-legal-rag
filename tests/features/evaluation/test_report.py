from src.features.evaluation.application.use_cases.build_report import BuildReportUseCase
from src.features.evaluation.infrastructure.jsonl_result_store import JsonlResultStore


def test_report_retrieval_and_answer_rows(tmp_path):
    b, a = JsonlResultStore(tmp_path / "b"), JsonlResultStore(tmp_path / "a")
    b.append("P1", {"qid": "q1", "ranked": ["x", "g"], "llm_calls": 0, "latency_ms": 10})
    b.append("P1", {"qid": "q2", "ranked": ["g2"], "llm_calls": 0, "latency_ms": 30})
    a.append("P1", {"qid": "q1", "faithfulness": 1.0, "answer_relevancy": None, "gold_in_context": True,
                    "gold_cited": False, "refused": False, "dropped_citations": 1, "llm_calls": 1, "latency_ms": 5})
    rp = BuildReportUseCase(b, a)
    r = rp.retrieval_rows(["P1", "P2"], {"q1": {"g"}, "q2": {"g2"}}, {"q1", "q2"})
    assert len(r) == 1 and r[0]["MRR@10"] == 0.75 and r[0]["Hit@1"] == 0.5 and r[0]["p50_ms"] == 20
    ans = rp.answer_rows(["P1"])[0]
    assert ans["faithfulness"] == 1.0 and ans["answer_relevancy"] is None and ans["gold_cited"] == 0
    assert "**0.75**" in rp.to_markdown(r)
