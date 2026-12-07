"""共用測試 fixtures、輕量假件，以及整合測試前置條件的集中檢查。

Unit / API 測試不得呼叫 Embedding API、依賴真實 Qdrant 或呼叫 LLM，
因此提供 Fake Embedding 與 Fake Vector Store，並以暫存 SQLite / 上傳目錄運行。

整合測試前置條件與 ``external_api`` 的 opt-in 規則見 :mod:`tests.prerequisites`。
"""
from __future__ import annotations

import pytest

from app.core.config import Settings
from app.core.exceptions import VectorStoreError
from app.repositories.document_repository import DocumentRepository
from app.services.indexing_service import IndexingService
from tests import prerequisites as prereq


class FakeEmbeddingService:
    """以字元數近似 token 數；產生固定維度的零向量，不載入任何模型。"""

    dimension = 8

    def count_tokens(self, text: str) -> int:
        return len(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * self.dimension for _ in texts]

    def embed_query(self, question: str) -> list[float]:
        return [0.0] * self.dimension


class FakeVectorStore:
    """記錄 upsert / delete 呼叫的記憶體向量庫，可注入失敗以驗證回滾與刪除順序。"""

    def __init__(self) -> None:
        self.points: dict[str, list] = {}
        self.upsert_should_fail = False
        self.delete_should_fail = False
        # 若外部指派一個 list，delete 時會 append "qdrant"（供刪除順序測試）
        self.order: list[str] | None = None

    def upsert_chunks(self, chunks, vectors) -> None:
        if self.upsert_should_fail:
            raise VectorStoreError("注入的 upsert 失敗（測試）")
        for chunk in chunks:
            self.points.setdefault(chunk.document_id, []).append(chunk)

    def delete_by_document_id(self, document_id: str) -> None:
        if self.delete_should_fail:
            raise VectorStoreError("注入的 delete 失敗（測試）")
        if self.order is not None:
            self.order.append("qdrant")
        self.points.pop(document_id, None)

    def count_by_document_id(self, document_id: str) -> int:
        return len(self.points.get(document_id, []))


@pytest.fixture
def settings(tmp_path) -> Settings:
    """全部指向暫存路徑；qdrant_url 不會被 unit 測試使用。"""
    return Settings(
        app_env="test",
        upload_dir=str(tmp_path / "uploads"),
        sqlite_path=str(tmp_path / "metadata.db"),
        qdrant_url=":memory:",
        chunk_size_chars=600,
        chunk_overlap_chars=100,
        embedding_max_tokens=480,
    )


@pytest.fixture
def repository(settings) -> DocumentRepository:
    return DocumentRepository(settings.sqlite_path)


@pytest.fixture
def fake_embedding() -> FakeEmbeddingService:
    return FakeEmbeddingService()


@pytest.fixture
def fake_vector_store() -> FakeVectorStore:
    return FakeVectorStore()


@pytest.fixture
def indexing_service(settings, repository, fake_embedding, fake_vector_store) -> IndexingService:
    return IndexingService(
        settings=settings,
        repository=repository,
        embedding_service=fake_embedding,
        vector_store=fake_vector_store,
    )


# ---------------------------------------------------------------------------
# 整合測試前置條件（v1.3.1）
# ---------------------------------------------------------------------------
_PREREQ_RESULTS: dict[str, prereq.Prerequisite] = {}
_GATED: dict[str, int] = {"skipped": 0, "failed": 0}


def pytest_collection_modifyitems(config, items):
    """external_api 測試只有在 ``-m external_api`` 明確要求時才收集。"""
    markexpr = config.getoption("markexpr", default="") or ""
    if prereq.explicitly_requested(markexpr, prereq.EXTERNAL_API):
        return
    keep, dropped = [], []
    for item in items:
        (dropped if item.get_closest_marker(prereq.EXTERNAL_API) else keep).append(item)
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = keep


def _prerequisite_results() -> dict[str, prereq.Prerequisite]:
    if not _PREREQ_RESULTS:
        import os

        _PREREQ_RESULTS["Qdrant"] = prereq.check_qdrant(
            prereq.default_qdrant_url(), prereq.http_probe
        )
        try:
            # 與整合測試相同：Settings() 讀取環境變數與專案根目錄的 .env。
            s = Settings()
            _PREREQ_RESULTS["Embedding API"] = prereq.check_embedding(
                s.embedding_base_url, s.embedding_api_key, s.embedding_dimension
            )
        except Exception as exc:  # noqa: BLE001 - 設定本身錯誤也是前置條件不足
            _PREREQ_RESULTS["Embedding API"] = prereq.Prerequisite(
                "Embedding API", False, f"設定無法解析：{type(exc).__name__}"
            )
        _PREREQ_RESULTS["LLM"] = prereq.check_llm(os.environ)
    return _PREREQ_RESULTS


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    markers = {m.name for m in item.iter_markers()}
    needed = prereq.required_for(markers)
    if not needed:
        return
    results = _prerequisite_results()
    missing = [results[name] for name in needed if not results[name].ok]
    if not missing:
        return
    message = "整合測試前置條件不足：" + "；".join(f"{p.name}：{p.detail}" for p in missing)
    markexpr = item.config.getoption("markexpr", default="") or ""
    strict = any(
        prereq.explicitly_requested(markexpr, m)
        for m in (prereq.INTEGRATION, prereq.LLM_INTEGRATION)
        if m in markers
    )
    if strict:
        _GATED["failed"] += 1
        pytest.fail(message + "（以 -m 明確執行整合驗收時不得略過）", pytrace=False)
    _GATED["skipped"] += 1
    pytest.skip(message)


def pytest_terminal_summary(terminalreporter):
    if not (_GATED["skipped"] or _GATED["failed"]):
        return
    tr = terminalreporter
    tr.section("integration prerequisites")
    for p in _PREREQ_RESULTS.values():
        tr.write_line(f"{'OK  ' if p.ok else 'MISS'} {p.name}: {p.detail}")
    if _GATED["failed"]:
        tr.write_line(f"{_GATED['failed']} 個整合測試因前置條件不足而失敗（明確驗收模式）。")
    if _GATED["skipped"]:
        tr.write_line(
            f"{_GATED['skipped']} 個整合測試因前置條件不足而略過；"
            "整合驗收請以 -m integration / -m llm_integration 執行（缺少條件即失敗）。"
        )
