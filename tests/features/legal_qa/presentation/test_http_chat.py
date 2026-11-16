from unittest.mock import MagicMock
from dependency_injector import providers
from fastapi.testclient import TestClient
from src.features.legal_qa.domain.entities import Answer, Citation
from src.features.legal_qa.domain.exceptions import EmptyQuestionError, PipelineNotFoundError
from src.main import app


def client_with(execute):
    uc = MagicMock(); uc.execute.side_effect = execute
    app.container.answer_use_case.override(providers.Object(uc))
    return TestClient(app)


def test_chat_ok_returns_citations_and_disclaimer():
    c = client_with(lambda cmd: Answer("trả lời", [Citation("a", "Điều 1", "q")], False, cmd.pipeline))
    r = c.post("/chat", json={"question": "hỏi"})
    assert r.status_code == 200 and r.json()["citations"][0]["article_id"] == "a" and "tư vấn pháp lý" in r.json()["disclaimer"]


def test_chat_unknown_pipeline_returns_404():
    def boom(cmd): raise PipelineNotFoundError(cmd.pipeline)
    assert client_with(boom).post("/chat", json={"question": "x", "pipeline": "P0"}).status_code == 404


def test_chat_blank_question_returns_422():
    def boom(cmd): raise EmptyQuestionError()
    c = client_with(boom)
    assert c.post("/chat", json={"question": ""}).status_code == 422
    assert c.post("/chat", json={"question": "   "}).status_code == 422
