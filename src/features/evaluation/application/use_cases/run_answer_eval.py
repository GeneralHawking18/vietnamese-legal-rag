"""Use case đánh giá tầng câu trả lời (sinh câu trả lời + chấm)."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from src.core.logging import logger
from src.features.legal_qa.application.use_cases.answer_question import RetrieveCommand


@dataclass
class AnswerEvalCommand:
    """Đầu vào.

    Attributes:
        pipelines (list[str]): Pipeline cần chấm.
        queries (dict[str, str]): qid -> câu hỏi.
        qrels (dict[str, set[str]]): qid -> điều đúng.
        workers (int): Số luồng.
        use_ragas (bool): Có chấm RAGAS không.
    """

    pipelines: list[str]
    queries: dict[str, str]
    qrels: dict[str, set[str]]
    workers: int = 4
    use_ragas: bool = True


@dataclass
class RunAnswerEvalUseCase:
    """Sinh câu trả lời bằng AnswerQuestionUseCase, chấm chỉ số tự viết + RAGAS, ghi từng dòng.

    Attributes:
        answer: AnswerQuestionUseCase.
        articles: IArticleRepository.
        judge: RagasJudge (hoặc None).
        store: JsonlResultStore.
    """

    answer: object
    articles: object
    judge: object
    store: object

    def execute(self, command: AnswerEvalCommand) -> dict[str, int]:
        """Chạy phần còn thiếu cho từng pipeline."""
        ran = {}
        for name in command.pipelines:
            todo = [q for q in command.queries if q not in self.store.done(name)]
            logger.info(f"[AnswerEval] {name}: còn {len(todo)} câu")
            ran[name] = 0
            with ThreadPoolExecutor(command.workers) as pool:
                futs = [pool.submit(self.run_one, name, q, command) for q in todo]
                for f in as_completed(futs):
                    if (row := f.result()) is not None:
                        self.store.append(name, row)
                        ran[name] += 1
        return ran

    def run_one(self, pipeline: str, qid: str, command: AnswerEvalCommand) -> dict | None:
        """Một câu: trả lời, đo trích dẫn, chấm RAGAS; lỗi → None để chạy lại sau."""
        question, gold = command.queries[qid], command.qrels.get(qid, set())
        try:
            a = self.answer.execute(RetrieveCommand(question, pipeline))
            if a.llm_failed:
                logger.warning(f"[AnswerEval] {pipeline} {qid}: LLM lỗi, không ghi để chạy lại sau")
                return None
            scores = {"faithfulness": None, "answer_relevancy": None}
            if command.use_ragas and self.judge and not a.refused:
                ctx = [f"{x.title}\n{x.text}" for x in self.articles.get_many(list(a.context_ids))]
                scores = self.judge.score(question, a.text, ctx)
        except Exception as e:  # noqa: BLE001
            logger.error(f"[AnswerEval] {pipeline} {qid}: {type(e).__name__}: {e}")
            return None
        cited = {c.article_id for c in a.citations}
        return {
            "qid": qid, "question": question, "answer": a.text, "refused": a.refused,
            "citations": [c.__dict__ for c in a.citations], "dropped_citations": a.dropped_citations,
            "context_ids": list(a.context_ids), "gold": sorted(gold),
            "gold_in_context": bool(gold & set(a.context_ids)), "gold_cited": bool(gold & cited),
            "llm_calls": a.llm_calls, "latency_ms": round(a.latency_ms, 1), **scores,
        }
