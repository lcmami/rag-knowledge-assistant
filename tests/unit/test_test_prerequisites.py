"""整合測試前置條件與 external_api opt-in 規則（v1.3.1）。

v1.3.0 問題：
- ``external_api`` 標稱「預設不執行」，但沒有任何機制強制；單純執行 ``pytest`` 會實際連到外部 API。
- 前置條件分散在各檔：多數只在 Qdrant 不通時 skip，Embedding 未設定時則以大量 error 呈現，
  而明確執行整合驗收時又沒有任何「缺條件即失敗」的保證。
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from tests import prerequisites as prereq

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "expr,marker,expected",
    [
        ("", "external_api", False),
        (None, "integration", False),
        ("external_api", "external_api", True),
        ("integration or external_api", "external_api", True),
        ("not external_api", "external_api", False),
        ("not llm_integration", "integration", False),
        ("not llm_integration", "llm_integration", False),
        ("llm_integration", "integration", False),
        ("integration", "integration", True),
        ("integration and not llm_integration", "integration", True),
        ("llm_integration", "llm_integration", True),
    ],
)
def test_explicitly_requested(expr, marker, expected):
    assert prereq.explicitly_requested(expr, marker) is expected


def test_required_for_markers():
    assert prereq.required_for(set()) == ()
    assert prereq.required_for({"integration"}) == ("Qdrant", "Embedding API")
    assert prereq.required_for({"llm_integration"}) == ("Qdrant", "Embedding API", "LLM")


@pytest.mark.parametrize(
    "base_url,api_key,dim,missing",
    [
        ("", "", 0, ["EMBEDDING_BASE_URL", "EMBEDDING_API_KEY", "EMBEDDING_DIMENSION"]),
        ("http://x/v1", "k", 0, ["EMBEDDING_DIMENSION"]),
        ("http://x/v1", "", 1024, ["EMBEDDING_API_KEY"]),
    ],
)
def test_check_embedding_reports_each_missing_key(base_url, api_key, dim, missing):
    p = prereq.check_embedding(base_url, api_key, dim)
    assert p.ok is False
    for key in missing:
        assert key in p.detail


def test_check_embedding_ok():
    assert prereq.check_embedding("http://x/v1", "k", 1024).ok is True


def test_check_llm_reads_env_only():
    assert prereq.check_llm({}).ok is False
    assert prereq.check_llm({"LLM_BASE_URL": "u", "LLM_API_KEY": "k", "LLM_MODEL": "m"}).ok is True


def test_check_qdrant_uses_probe():
    assert prereq.check_qdrant("http://q:6333", lambda _u: True).ok is True
    assert prereq.check_qdrant("http://q:6333", lambda _u: False).ok is False


def test_http_probe_unreachable_returns_false():
    # 保留位址（RFC 5737 TEST-NET-1）+ 極短 timeout：不會真的連出。
    assert prereq.http_probe("http://192.0.2.1:9", timeout=0.2) is False


def _collect(*args: str) -> str:
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", *args],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=120,
    )
    return out.stdout + out.stderr


def test_external_api_tests_are_deselected_by_default():
    out = _collect("tests/integration/test_corpus_external_api.py")
    assert "test_corpus_external_api.py::" not in out
    assert "deselected" in out


def test_external_api_tests_are_collected_when_requested():
    out = _collect("tests/integration/test_corpus_external_api.py", "-m", "external_api")
    assert "test_corpus_external_api.py::" in out
