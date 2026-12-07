"""`.env.example` 必須可原樣使用（v1.3.1 修正）。

v1.3.0 缺陷：`.env.example` 的 ``EMBEDDING_DIMENSION=`` 為空字串，而設定欄位型別為 ``int``，
原樣複製成 ``.env``（README Quick Start 與 ``deploy.sh`` 的做法）會在 Settings 驗證階段
拋出 ``ValidationError``，API 無法啟動 —— 與文件宣稱的「未設定時仍可啟動、/ready 回 503」矛盾。
"""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.dependencies import build_services
from app.main import create_app

ENV_EXAMPLE = Path(__file__).resolve().parents[2] / ".env.example"


def _example_settings(tmp_path, **over) -> Settings:
    # 只覆寫容器路徑與 Qdrant 位置（/app/storage、http://qdrant:6333 僅在 compose 內有效），
    # 其餘全部取自 .env.example 原文。
    base = dict(
        qdrant_url=":memory:",
        sqlite_path=str(tmp_path / "meta.db"),
        upload_dir=str(tmp_path / "uploads"),
    )
    base.update(over)
    return Settings(_env_file=str(ENV_EXAMPLE), **base)


def test_env_example_parses_as_is(tmp_path):
    settings = _example_settings(tmp_path)
    assert settings.embedding_dimension == 0
    assert settings.embedding_base_url == ""
    assert settings.embedding_api_key == ""


def test_env_example_keys_all_exist_in_settings():
    """`.env.example` 不得出現 Settings 不認得的鍵（extra="ignore" 會靜默吃掉打錯的鍵）。"""
    fields = {name.upper() for name in Settings.model_fields}
    keys = {
        line.split("=", 1)[0].strip()
        for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#") and "=" in line
    }
    assert keys, ".env.example 不應為空"
    assert keys - fields == set()


@pytest.mark.parametrize("raw", ["", "   "])
def test_blank_embedding_dimension_means_unset(raw):
    assert Settings(_env_file=None, embedding_dimension=raw).embedding_dimension == 0


def test_embedding_dimension_still_rejects_garbage():
    with pytest.raises(Exception):
        Settings(_env_file=None, embedding_dimension="abc")


def test_blank_query_instruction_is_preserved():
    """bge-m3 的驗證設定需要空 instruction；不可被當成未設定而退回預設值。"""
    s = Settings(_env_file=None, embedding_query_instruction="")
    assert s.embedding_query_instruction == ""


def test_api_starts_with_env_example_and_reports_not_configured(monkeypatch, tmp_path):
    settings = _example_settings(tmp_path)
    monkeypatch.setenv("SKIP_STARTUP_SERVICES", "1")
    app = create_app()
    with TestClient(app) as c:
        app.state.settings = settings
        for name, svc in build_services(settings).items():
            setattr(app.state, name, svc)
        assert c.get("/health").status_code == 200
        r = c.get("/ready")
    assert r.status_code == 503
    assert r.json()["checks"]["embedding"] == "not_configured"
