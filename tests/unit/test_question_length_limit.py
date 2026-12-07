"""問題長度上限與實際 embedding 限制一致（v1.3.1 修正）。

v1.3.0 缺陷：API schema 允許 2000 字元，但 EmbeddingService.embed_query 以
``len(EMBEDDING_QUERY_INSTRUCTION + question) > EMBEDDING_MAX_TOKENS`` 拒絕，
導致約 461 字以上的合法請求回 ``500 EMBEDDING_ERROR``（使用者輸入錯誤被當成伺服器錯誤）。

修正後：超過實際上限即回 422 並說明上限；上限內照常進入檢索。
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.api.retrieve import max_question_chars
from app.core.config import Settings
from app.dependencies import get_rag_service, get_retrieval_service, get_settings
from app.main import create_app
from app.services.embedding_service import EmbeddingService
from app.services.rag_service import RagResult
from app.services.retrieval_service import RetrievalResult


class RecordingRetrieval:
    def __init__(self):
        self.questions: list[str] = []

    def retrieve(self, question: str, top_k: int) -> RetrievalResult:
        self.questions.append(question)
        return RetrievalResult(results=[], retrieval_time_ms=1)


class RecordingRag:
    def __init__(self):
        self.questions: list[str] = []

    async def answer(self, question: str, top_k: int) -> RagResult:
        self.questions.append(question)
        return RagResult(answer="ok", sources=[], retrieval_time_ms=1, generation_time_ms=1)


def _settings(**over) -> Settings:
    base = dict(embedding_max_tokens=480, embedding_query_instruction="為這個句子生成表示：")
    base.update(over)
    return Settings(_env_file=None, **base)


def _client(monkeypatch, settings: Settings):
    monkeypatch.setenv("SKIP_STARTUP_SERVICES", "1")
    app = create_app()
    retrieval, rag = RecordingRetrieval(), RecordingRag()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_retrieval_service] = lambda: retrieval
    app.dependency_overrides[get_rag_service] = lambda: rag
    return TestClient(app, raise_server_exceptions=False), retrieval, rag


def test_limit_accounts_for_query_instruction():
    s = _settings()
    assert max_question_chars(s) == 480 - len("為這個句子生成表示：")


def test_limit_without_instruction_is_full_budget():
    assert max_question_chars(_settings(embedding_query_instruction="")) == 480


def test_misconfigured_instruction_is_not_reported_as_client_error():
    assert max_question_chars(_settings(embedding_max_tokens=5)) is None


@pytest.mark.parametrize("path", ["/api/retrieve", "/api/query"])
def test_question_at_limit_is_accepted(monkeypatch, path):
    s = _settings()
    client, retrieval, rag = _client(monkeypatch, s)
    question = "字" * max_question_chars(s)
    with client as c:
        r = c.post(path, json={"question": question})
    assert r.status_code == 200
    assert (retrieval.questions or rag.questions) == [question]


@pytest.mark.parametrize("path", ["/api/retrieve", "/api/query"])
def test_question_over_limit_returns_422_not_500(monkeypatch, path):
    s = _settings()
    client, retrieval, rag = _client(monkeypatch, s)
    limit = max_question_chars(s)
    with client as c:
        r = c.post(path, json={"question": "字" * (limit + 1)})
    assert r.status_code == 422
    assert str(limit) in r.json()["detail"]
    # 不得進入 embedding / 檢索。
    assert retrieval.questions == [] and rag.questions == []


def test_limit_matches_embedding_service_behaviour():
    """API 允許的最長問題，EmbeddingService 不得以超長拒絕；多一字則必拒。"""
    s = _settings()
    svc = EmbeddingService(
        model_name="m", query_instruction=s.embedding_query_instruction,
        max_tokens=s.embedding_max_tokens, base_url="", api_key="", dimension=0,
    )
    limit = max_question_chars(s)
    ok_text = f"{s.embedding_query_instruction}{'字' * limit}"
    too_long = f"{s.embedding_query_instruction}{'字' * (limit + 1)}"
    assert svc.count_tokens(ok_text) <= s.embedding_max_tokens
    assert svc.count_tokens(too_long) > s.embedding_max_tokens
