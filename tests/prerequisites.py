"""整合測試的前置條件判斷（v1.3.1）。

規則（由 ``tests/conftest.py`` 的 hook 套用）：

- ``external_api``：只有在 ``-m`` 明確要求（例如 ``-m external_api``）時才收集；
  其餘情況一律 deselect，預設測試不會連到外部公開 API。
- ``integration`` / ``llm_integration``：前置條件（Qdrant、Embedding API、LLM）在**同一處**檢查。
  - 以 ``-m integration`` / ``-m llm_integration`` 明確執行（＝驗收）時，缺少前置條件 → **fail**，
    不以 skip 掩蓋驗收失敗。
  - 未明確選取（例如單純執行 ``pytest``）時，缺少前置條件 → skip，並在 summary 印出一次原因。
  前置條件齊備但服務實際呼叫失敗 → 測試照常失敗（不在此攔截）。

本模組為純函式，方便單元測試；不 import pytest。
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Callable, Mapping, Optional

INTEGRATION = "integration"
LLM_INTEGRATION = "llm_integration"
EXTERNAL_API = "external_api"

LLM_ENV_KEYS = ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL")


def explicitly_requested(markexpr: Optional[str], marker: str) -> bool:
    """``-m`` 運算式是否**正向**點名 ``marker``（``not marker`` 不算）。

    以完整 marker 名稱比對：``integration`` 不會因 ``llm_integration`` 而成立。
    """
    if not markexpr:
        return False
    pattern = rf"(?<![\w])(not\s+)?{re.escape(marker)}(?![\w])"
    return any(not m.group(1) for m in re.finditer(pattern, markexpr))


@dataclass(frozen=True)
class Prerequisite:
    name: str
    ok: bool
    detail: str


def check_qdrant(url: str, probe: Callable[[str], bool]) -> Prerequisite:
    reachable = probe(url)
    return Prerequisite("Qdrant", reachable, f"{url} {'可連線' if reachable else '無法連線'}")


def check_embedding(base_url: str, api_key: str, dimension: int) -> Prerequisite:
    missing = [
        name
        for name, value in (
            ("EMBEDDING_BASE_URL", base_url),
            ("EMBEDDING_API_KEY", api_key),
            ("EMBEDDING_DIMENSION", dimension if dimension and dimension > 0 else ""),
        )
        if not value
    ]
    if missing:
        return Prerequisite("Embedding API", False, f"未設定 {', '.join(missing)}（.env 或環境變數）")
    return Prerequisite("Embedding API", True, "已設定")


def check_llm(env: Mapping[str, str]) -> Prerequisite:
    # LLM smoke test 以環境變數（非 .env）讀取設定，故此處同樣只看環境變數。
    missing = [k for k in LLM_ENV_KEYS if not env.get(k)]
    if missing:
        return Prerequisite("LLM", False, f"未設定環境變數 {', '.join(missing)}")
    return Prerequisite("LLM", True, "已設定")


def required_for(markers: set[str]) -> tuple[str, ...]:
    """依測試的 marker 決定需要哪些前置條件。"""
    if LLM_INTEGRATION in markers:
        return ("Qdrant", "Embedding API", "LLM")
    if INTEGRATION in markers:
        return ("Qdrant", "Embedding API")
    return ()


def http_probe(url: str, timeout: float = 3.0) -> bool:
    """以 GET {url}/collections 確認 Qdrant 可連線（不依賴 qdrant-client）。"""
    import urllib.request

    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/collections", timeout=timeout) as r:
            return 200 <= r.status < 300
    except Exception:  # noqa: BLE001
        return False


def default_qdrant_url(env: Mapping[str, str] = os.environ) -> str:
    return env.get("QDRANT_URL", "http://localhost:6333")
