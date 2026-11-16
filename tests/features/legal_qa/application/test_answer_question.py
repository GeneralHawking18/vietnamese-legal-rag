from unittest.mock import MagicMock
import pytest
from src.features.legal_qa.ai.rag.generators.custom_cited_answer_generator import CitedAnswerGenerator
from src.features.legal_qa.application.use_cases.answer_question import AnswerQuestionUseCase, RetrieveCommand, RetrieveUseCase
from src.features.legal_qa.domain.entities import Chunk, LegalArticle, RetrievalResult, RetrievedChunk
from src.features.legal_qa.domain.exceptions import EmptyQuestionError


def make_uc(llm_out):
    pipe = MagicMock(); pipe.retrieve.return_value = RetrievalResult([RetrievedChunk(Chunk("a#0", "a", "t", 0), 1)], llm_calls=1)
    reg = MagicMock(); reg.get.return_value = pipe
    repo = MagicMock(); repo.get_many.return_value = [LegalArticle("a", "d", "Điều 1", "nội dung")]
    llm = MagicMock(); llm.complete.return_value = llm_out
    return AnswerQuestionUseCase(RetrieveUseCase(reg), repo, CitedAnswerGenerator(llm))


def test_answer_when_citation_unknown_should_drop_and_refuse():
    a = make_uc('{"answer":"x [zz]","citations":[{"article_id":"zz","quote":"q"}],"insufficient":false}').execute(RetrieveCommand("hỏi"))
    assert a.refused and a.citations == [] and a.llm_calls == 2


def test_answer_when_valid_should_keep_citation_with_title():
    a = make_uc('{"answer":"x [a]","citations":[{"article_id":"a","quote":"nội dung"}],"insufficient":false}').execute(RetrieveCommand("hỏi"))
    assert not a.refused and a.citations[0].title == "Điều 1" and a.context_ids == ("a",)


def test_answer_when_insufficient_should_refuse():
    assert make_uc('{"answer":"","citations":[{"article_id":"a","quote":""}],"insufficient":true}').execute(RetrieveCommand("hỏi")).refused


def test_answer_when_json_broken_twice_should_refuse_gracefully():
    a = make_uc("lỗi").execute(RetrieveCommand("hỏi"))
    assert a.refused and a.llm_calls == 3


def test_retrieve_when_question_blank_should_raise():
    with pytest.raises(EmptyQuestionError):
        make_uc("{}").execute(RetrieveCommand("   "))


def test_answer_when_llm_call_fails_should_flag_llm_failed():
    from src.features.legal_qa.domain.exceptions import LLMProviderError
    uc = make_uc("x"); uc.generator.llm.complete.side_effect = LLMProviderError("limit")
    a = uc.execute(RetrieveCommand("hỏi"))
    assert a.llm_failed and a.refused
