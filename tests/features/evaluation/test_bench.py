import math
from unittest.mock import MagicMock
import pytest
from src.features.evaluation.application.use_cases.run_retrieval_benchmark import BenchCommand, RunRetrievalBenchmarkUseCase
from src.features.evaluation.domain.metrics import hit_at_k, mrr_at_k, ndcg_at_k, percentile, recall_at_k
from src.features.evaluation.infrastructure.jsonl_result_store import JsonlResultStore
from src.features.legal_qa.domain.entities import Chunk, RetrievalResult, RetrievedChunk


def test_metrics_values():
    ranked, rel = ["b", "a", "c"], {"a"}
    assert mrr_at_k(ranked, rel, 10) == 0.5 and hit_at_k(ranked, rel, 1) == 0 and hit_at_k(ranked, rel, 2) == 1
    assert ndcg_at_k(ranked, rel, 10) == pytest.approx(1 / math.log2(3))
    assert recall_at_k(["a", "x"], {"a", "b"}, 2) == 0.5 and percentile([1, 2, 3, 4], 50) == 2.5


def test_bench_when_some_done_should_only_run_remaining(tmp_path):
    store = JsonlResultStore(tmp_path)
    store.append("P1", {"qid": "q1", "ranked": []}); store.append("P1", {"qid": "q2", "ranked": []})
    with (tmp_path / "P1.jsonl").open("a") as f: f.write('{"qid": "q3", "ran')  # dòng hỏng
    ret = MagicMock(); ret.execute.return_value = RetrievalResult([RetrievedChunk(Chunk("a#0", "a", "", 0), 1)])
    out = RunRetrievalBenchmarkUseCase(ret, store).execute(BenchCommand(["P1"], {"q1": "x", "q2": "y", "q3": "z"}))
    assert out == {"P1": 1} and ret.execute.call_count == 1 and store.done("P1") == {"q1", "q2", "q3"}


def test_bench_when_query_raises_should_skip_not_crash(tmp_path):
    ret = MagicMock(); ret.execute.side_effect = RuntimeError("x")
    assert RunRetrievalBenchmarkUseCase(ret, JsonlResultStore(tmp_path)).execute(BenchCommand(["P1"], {"q": "x"})) == {"P1": 0}


def test_bench_when_llm_failed_should_not_record(tmp_path):
    ret = MagicMock(); ret.execute.return_value = RetrievalResult([], trace={"llm_failed": True})
    store = JsonlResultStore(tmp_path)
    assert RunRetrievalBenchmarkUseCase(ret, store).execute(BenchCommand(["P6"], {"q": "x"})) == {"P6": 0}
    assert store.done("P6") == set()


def test_paired_bootstrap_detects_clear_gain_and_no_gain():
    from src.features.evaluation.domain.significance import paired_bootstrap
    r = paired_bootstrap([0.0] * 100, [1.0] * 60 + [0.0] * 40, n=2000)
    assert r["delta"] == pytest.approx(0.6) and r["p"] < 0.01 and r["ci_low"] > 0.4
    same = paired_bootstrap([0, 1] * 50, [1, 0] * 50, n=2000)
    assert same["delta"] == 0 and same["p"] > 0.5
