"""Embedding Fingerprint 的 provider 識別與 endpoint 快取隔離（v1.3.1 修正）。

v1.3.0 缺陷：``EmbeddingFingerprint.from_service`` 預設 ``provider="sentence_transformers"``，
而所有正式呼叫點（Admin API、deploy builder、trial runner）都未傳 provider，
導致外部 Embedding API 產生的向量在 cache / deploy report 中被標成本機 sentence-transformers；
且 endpoint 不在 fingerprint 內，不同 endpoint 上同名、同維度的模型會共用 embedding cache。
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.services.embedding_service import EmbeddingService
from evaluation.v11.embedding_fingerprint import (
    PROVIDER_UNKNOWN,
    EmbeddingFingerprint,
    make_fingerprint,
    stable_endpoint_identifier,
)


def _svc(base_url="http://localhost:11434/v1", api_key="secret-key", model="bge-m3", dim=1024):
    return EmbeddingService(
        model_name=model, query_instruction="", max_tokens=480,
        base_url=base_url, api_key=api_key, dimension=dim,
    )


def test_api_embedding_service_is_identified_as_openai_compatible():
    fp = EmbeddingFingerprint.from_service(_svc())
    assert fp.provider == "openai_compatible"
    assert fp.to_canonical_dict()["provider"] == "openai_compatible"


def test_service_without_provider_is_unknown_not_sentence_transformers():
    fake = SimpleNamespace(model_name="m", dimension=8)
    fp = EmbeddingFingerprint.from_service(fake)
    assert fp.provider == PROVIDER_UNKNOWN


def test_explicit_provider_argument_still_wins():
    fp = EmbeddingFingerprint.from_service(_svc(), provider="custom")
    assert fp.provider == "custom"


def test_different_endpoints_do_not_share_cache_keys():
    local = EmbeddingFingerprint.from_service(_svc(base_url="http://localhost:11434/v1"))
    remote = EmbeddingFingerprint.from_service(_svc(base_url="https://api.example.com/v1"))
    assert local.fingerprint_hash() != remote.fingerprint_hash()
    assert local.cache_key("同一段文字") != remote.cache_key("同一段文字")


def test_same_endpoint_and_model_share_cache_keys():
    a = EmbeddingFingerprint.from_service(_svc(base_url="http://localhost:11434/v1"))
    b = EmbeddingFingerprint.from_service(_svc(base_url="http://LOCALHOST:11434/v1/"))
    assert a.cache_key("x") == b.cache_key("x")


def test_api_key_change_does_not_change_fingerprint_and_is_never_included():
    a = EmbeddingFingerprint.from_service(_svc(api_key="key-one"))
    b = EmbeddingFingerprint.from_service(_svc(api_key="key-two"))
    assert a.fingerprint_hash() == b.fingerprint_hash()
    assert "key-one" not in repr(a.to_canonical_dict())


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("http://localhost:11434/v1", "http://localhost:11434/v1"),
        ("https://user:pw@API.Example.com:8443/v1/?token=abc#frag", "https://api.example.com:8443/v1"),
        ("http://host.docker.internal:11434/v1/", "http://host.docker.internal:11434/v1"),
        ("", ""),
        ("not a url", ""),
    ],
)
def test_endpoint_identifier_strips_credentials_and_query(raw, expected):
    assert stable_endpoint_identifier(raw) == expected


def test_endpoint_credentials_never_reach_canonical_dict():
    fp = EmbeddingFingerprint.from_service(_svc(base_url="https://user:pw@h.example/v1?token=abc"))
    blob = repr(fp.to_canonical_dict())
    assert "pw" not in blob and "token" not in blob and "user" not in blob
    assert fp.to_canonical_dict()["endpoint"] == "https://h.example/v1"


def test_fingerprint_without_endpoint_keeps_pre_v131_hash_shape():
    """無 endpoint（本機 provider / 測試 fixture）時 canonical dict 不新增欄位 → 既有 hash 不變。"""
    fp = make_fingerprint(provider="sentence_transformers", model_name="BAAI/bge-small-zh-v1.5",
                          model_revision=None, dimension=512, normalize_embeddings=True,
                          pooling_mode="cls")
    assert "endpoint" not in fp.to_canonical_dict()
    assert set(fp.to_canonical_dict()) == {
        "provider", "model_name", "model_revision", "dimension",
        "normalize_embeddings", "pooling_mode", "cache_schema_version",
    }


def test_v130_api_fingerprint_no_longer_matches():
    """相容性：v1.3.0 對同一 API 服務算出的 hash（provider 誤標、無 endpoint）不再命中。"""
    v130 = make_fingerprint(provider="sentence_transformers", model_name="bge-m3",
                            model_revision=None, dimension=1024, normalize_embeddings=True,
                            pooling_mode=None)
    v131 = EmbeddingFingerprint.from_service(_svc())
    assert v130.fingerprint_hash() != v131.fingerprint_hash()
