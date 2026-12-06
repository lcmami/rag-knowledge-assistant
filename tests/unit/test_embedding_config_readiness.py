"""v1.3 Embedding API 設定檢查與 readiness（v1.3.0 封版修正）。

修正前：
- 未設定 EMBEDDING_DIMENSION（=0）時，lifespan 以維度 0 建立 collection，Qdrant 回 400，API 無法啟動。
- /ready 只檢查 embedding service 物件存在，Embedding API 未設定時仍回 "loaded"。
"""
from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import APIConnectionError

from app.core.config import Settings
from app.core.exceptions import EmbeddingError
from app.dependencies import build_services
from app.main import create_app
from app.services.embedding_service import EmbeddingService


def _svc(base_url="http://embed.local/v1", api_key="k", dimension=4, **kw) -> EmbeddingService:
    return EmbeddingService(
        model_name=kw.get("model_name", "test-embed"),
        query_instruction=kw.get("query_instruction", "Q:"),
        max_tokens=480,
        base_url=base_url,
        api_key=api_key,
        dimension=dimension,
    )


class FakeEmbeddingsAPI:
    def __init__(self, dim: int | None = None, error: Exception | None = None):
        self.dim = dim
        self.error = error
        self.calls: list[dict] = []

    def create(self, model, input):  # noqa: A002 - 對齊 OpenAI SDK 參數名
        self.calls.append({"model": model, "input": list(input)})
        if self.error is not None:
            raise self.error
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=[3.0] + [0.0] * (self.dim - 1)) for _ in input]
        )


def _with_fake(svc: EmbeddingService, api: FakeEmbeddingsAPI) -> EmbeddingService:
    svc._client = SimpleNamespace(embeddings=api)
    return svc


# --------------------------------------------------------------------------
# configured
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "base_url,api_key,dimension",
    [("", "k", 4), ("http://x/v1", "", 4), ("http://x/v1", "k", 0)],
)
def test_incomplete_settings_are_not_configured(base_url, api_key, dimension):
    svc = _svc(base_url=base_url, api_key=api_key, dimension=dimension)
    assert svc.configured is False
    with pytest.raises(EmbeddingError, match="EMBEDDING_DIMENSION"):
        svc.embed_query("E102")


def test_complete_settings_are_configured():
    assert _svc().configured is True


# --------------------------------------------------------------------------
# 設定正確生效：model 名稱、query instruction、可配置維度、L2 normalize
# --------------------------------------------------------------------------
@pytest.mark.parametrize("dim", [256, 384, 1024])
def test_configured_dimension_is_accepted_and_vectors_normalized(dim):
    api = FakeEmbeddingsAPI(dim=dim)
    svc = _with_fake(_svc(dimension=dim, model_name="m-x", query_instruction="Q:"), api)

    vec = svc.embed_query("E102")

    assert len(vec) == dim
    assert vec[0] == pytest.approx(1.0)  # [3,0,...] → L2 normalize → [1,0,...]
    assert api.calls[0] == {"model": "m-x", "input": ["Q:E102"]}


def test_documents_are_not_prefixed_with_query_instruction():
    api = FakeEmbeddingsAPI(dim=4)
    svc = _with_fake(_svc(query_instruction="Q:"), api)
    svc.embed_documents(["chunk"])
    assert api.calls[0]["input"] == ["chunk"]


def test_dimension_mismatch_is_rejected():
    svc = _with_fake(_svc(dimension=512), FakeEmbeddingsAPI(dim=384))
    with pytest.raises(EmbeddingError) as ei:
        svc.embed_query("E102")
    assert ei.value.details == {"expected": 512, "actual": 384}


def test_api_failure_is_wrapped_without_leaking_provider_details():
    err = APIConnectionError(request=httpx.Request("POST", "http://secret-host/v1/embeddings"))
    svc = _with_fake(_svc(), FakeEmbeddingsAPI(error=err))
    with pytest.raises(EmbeddingError) as ei:
        svc.embed_query("E102")
    assert ei.value.details == {"error_type": "APIConnectionError"}
    assert "secret-host" not in ei.value.message


# --------------------------------------------------------------------------
# 啟動：未設定 Embedding 不得建立維度 0 的 collection
# --------------------------------------------------------------------------
def _settings(tmp_path, **over) -> Settings:
    base = dict(
        qdrant_url=":memory:",
        sqlite_path=str(tmp_path / "meta.db"),
        upload_dir=str(tmp_path / "uploads"),
        embedding_base_url="",
        embedding_api_key="",
        embedding_dimension=0,
    )
    base.update(over)
    return Settings(_env_file=None, **base)


def test_build_services_skips_collection_when_embedding_not_configured(tmp_path):
    services = build_services(_settings(tmp_path))
    vs = services["vector_store"]
    assert vs.client.collection_exists(vs.collection) is False


def test_build_services_creates_collection_with_configured_dimension(tmp_path):
    services = build_services(
        _settings(tmp_path, embedding_base_url="http://x/v1", embedding_api_key="k", embedding_dimension=768)
    )
    vs = services["vector_store"]
    info = vs.client.get_collection(vs.collection)
    assert info.config.params.vectors.size == 768


# --------------------------------------------------------------------------
# /ready
# --------------------------------------------------------------------------
def _ready(monkeypatch, tmp_path, **over):
    settings = _settings(tmp_path, **over)
    monkeypatch.setenv("SKIP_STARTUP_SERVICES", "1")
    app = create_app()
    with TestClient(app) as c:
        app.state.settings = settings
        for name, svc in build_services(settings).items():
            setattr(app.state, name, svc)
        return c.get("/ready")


def test_ready_reports_embedding_not_configured(monkeypatch, tmp_path):
    r = _ready(monkeypatch, tmp_path)
    assert r.status_code == 503
    body = r.json()
    assert body["status"] == "not_ready"
    assert body["checks"]["embedding"] == "not_configured"
    assert body["checks"]["collection"] == "unknown"


def test_ready_reports_embedding_loaded_when_configured(monkeypatch, tmp_path):
    r = _ready(
        monkeypatch, tmp_path,
        embedding_base_url="http://x/v1", embedding_api_key="k", embedding_dimension=8,
        llm_base_url="http://llm/v1", llm_api_key="k", llm_model="m",
    )
    body = r.json()
    assert body["checks"]["embedding"] == "loaded"
    assert body["checks"]["collection"] == "ok"
    assert r.status_code == 200
