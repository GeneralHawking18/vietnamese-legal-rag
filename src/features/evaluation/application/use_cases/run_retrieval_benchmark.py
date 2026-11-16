"""Use case chạy benchmark truy hồi cho nhiều pipeline."""
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from src.core.logging import logger
from src.features.legal_qa.application.use_cases.answer_question import RetrieveCommand


@dataclass
class BenchCommand:
    """Đầu vào benchmark.

    Attributes:
        pipelines (list[str]): Tên pipeline.
        queries (dict[str, str]): qid -> câu hỏi.
        workers (int): Số luồng song song.
        top_n (int): Số điều lưu lại mỗi câu.
    """

    pipelines: list[str]
    queries: dict[str, str]
    workers: int = 1
    top_n: int = 10


@dataclass
class RunRetrievalBenchmarkUseCase:
    """Chạy từng pipeline trên các câu chưa có kết quả, ghi ngay từng dòng.

    Attributes:
        retrieve: RetrieveUseCase.
        store: JsonlResultStore.
    """

    retrieve: object
    store: object

    def execute(self, command: BenchCommand) -> dict[str, int]:
        """Trả số câu đã chạy mới cho mỗi pipeline. Lỗi một câu không làm dừng cả lượt."""
        ran: dict[str, int] = {}
        for name in command.pipelines:
            todo = [q for q in command.queries if q not in self.store.done(name)]
            logger.info(f"[Bench] {name}: còn {len(todo)}/{len(command.queries)} câu")
            ran[name] = 0
            with ThreadPoolExecutor(max_workers=command.workers) as pool:
                futs = {pool.submit(self.run_one, name, q, command.queries[q], command.top_n): q for q in todo}
                for i, f in enumerate(as_completed(futs), start=1):
                    row = f.result()
                    if row:
                        self.store.append(name, row)
                        ran[name] += 1
                    if i % 100 == 0:
                        logger.info(f"[Bench] {name}: {i}/{len(todo)}")
        return ran

    def run_one(self, pipeline: str, qid: str, question: str, top_n: int) -> dict | None:
        """Chạy một câu; lỗi bất ngờ → None (sẽ chạy lại lần sau)."""
        t0 = time.perf_counter()
        try:
            r = self.retrieve.execute(RetrieveCommand(question, pipeline))
        except Exception as e:  # noqa: BLE001 — một câu lỗi không được làm hỏng cả lượt chạy qua đêm
            logger.error(f"[Bench] {pipeline} {qid} lỗi: {type(e).__name__}: {e}")
            return None
        if r.trace.get("llm_failed"):
            logger.warning(f"[Bench] {pipeline} {qid}: LLM lỗi, không ghi để chạy lại sau")
            return None
        return {"qid": qid, "ranked": r.top_articles(top_n), "llm_calls": r.llm_calls,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1), "trace": r.trace}
