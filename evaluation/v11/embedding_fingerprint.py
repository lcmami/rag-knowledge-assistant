"""Embedding Fingerprint 與 Cache Key（v1.1 Slice 3 §十四 / §十五）。

**Fingerprint**：涵蓋實際影響向量輸出的設定（provider / model / revision / dimension /
normalize / pooling / cache schema version）。fingerprint hash 改變 → 必 cache miss。

**Cache Key**：``SHA256(key_algo_version + cache_schema_version + fingerprint_hash +
sha256(exact_embedding_input_text))``。**只**取決於模型 fingerprint 與**實際送給 embedding
model 的完整 UTF-8 文字**（含 section prefix / context / core），**不含** document_id / page /
section / chunk_index / identifier metadata / identifier_normalization_version / trial_id /
collection / threshold / top_k / candidate 參數。故：

- 相同文字 + 相同模型（即使來自不同 Trial / 文件位置）→ 重用向量（Hit）。
- 只改 threshold / top_k / identifier version → 文字與 fingerprint 不變 → Hit。
- 開啟 section prefix / 改 prefix 格式版本 → 文字改變 → Miss。

安全（§十四.1/2、§十五.4）：不含 API key；不含本機絕對模型路徑（路徑 → 穩定 model identifier）。

v1.3.1：Embedding 改為外部 OpenAI-compatible API 後，provider 改由 service 自身宣告
（``EmbeddingService.provider = "openai_compatible"``），不再預設為 ``sentence_transformers``；
並把**去除帳密與 query string 的 endpoint** 納入 fingerprint，讓不同 endpoint 上同名、同維度
的模型不會共用快取。相容性：v1.3.0 以前產生的 fingerprint hash 與 cache key 將不再命中
（舊快取保留、不刪除，只是不再被讀取）；預先記錄的 ``expected_embedding_fingerprint_hash``
需以新值重新取得。
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Optional
from urllib.parse import urlsplit

from evaluation.v11.hashing import canonical_json

# Cache schema 版本（納入 fingerprint 與 cache key；§十四/§十五）。
CACHE_SCHEMA_VERSION = "v1"
# Cache Key 推導演算法版本（§十五.5：算法需版本化）。
CACHE_KEY_ALGO_VERSION = "v1"

# fingerprint 分隔用不可見字元（避免欄位串接歧義）。
_SEP = "\x1f"

REVISION_UNKNOWN = "unknown"
POOLING_UNKNOWN = "unknown"
PROVIDER_UNKNOWN = "unknown"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_model_identifier(model_name: str) -> str:
    """把 model 設定轉為**穩定、不含私人絕對路徑**的 identifier（§十四.2）。

    - HuggingFace repo id（如 ``BAAI/bge-small-zh-v1.5``）原樣保留。
    - 絕對 / 含 OS 分隔符的本機路徑 → 取最後一段目錄名（穩定、不外洩私人目錄）。
    """
    if not model_name:
        return ""
    # 判斷與平台無關（v1.3.1）：原本依賴 os.path / os.sep，在 Linux 上會把 repo id
    # 的 "/" 當成路徑分隔符而截斷，Windows 路徑也不會被去除。
    if _looks_like_local_path(model_name):
        last = re.split(r"[\\/]", model_name.rstrip("/\\"))[-1]
        return last or model_name
    return model_name


def _looks_like_local_path(value: str) -> bool:
    """POSIX 絕對 / 相對路徑、家目錄、Windows 磁碟機或 UNC 路徑、含反斜線者視為本機路徑。"""
    return (
        value.startswith(("/", "~", "./", "../", ".\\", "..\\"))
        or "\\" in value
        or re.match(r"^[A-Za-z]:", value) is not None
        or value.count("/") > 1
    )


def stable_endpoint_identifier(base_url: str) -> str:
    """把 embedding endpoint 轉為**不含帳密、query string、fragment** 的穩定 identifier。

    例：``https://user:pw@API.example.com:8443/v1/?k=x`` → ``https://api.example.com:8443/v1``。
    無法解析或未設定時回空字串（fingerprint 不納入 endpoint 欄位）。
    """
    if not base_url or not base_url.strip():
        return ""
    try:
        parts = urlsplit(base_url.strip())
        host = (parts.hostname or "").lower()
        port = parts.port
    except ValueError:
        return ""
    if not parts.scheme or not host:
        return ""
    netloc = f"{host}:{port}" if port else host
    path = parts.path.rstrip("/")
    return f"{parts.scheme.lower()}://{netloc}{path}"


def text_sha256(text: str) -> str:
    """embedding input text 的 exact UTF-8 SHA-256（§十五.1：不依賴 python hash()）。"""
    return _sha256(text)


@dataclass(frozen=True)
class EmbeddingFingerprint:
    provider: str
    model_name: str
    model_revision: str
    dimension: int
    normalize_embeddings: bool
    pooling_mode: str
    cache_schema_version: str = CACHE_SCHEMA_VERSION
    #: 已去識別化的 endpoint（見 :func:`stable_endpoint_identifier`）；本機 provider 為空字串。
    endpoint: str = ""

    def to_canonical_dict(self) -> dict[str, Any]:
        """deterministic、不含敏感資訊的 fingerprint（供 hash 與 Report）。

        ``endpoint`` 僅在有值時納入，使無 endpoint 的 fingerprint（本機 provider / 測試）
        與 v1.3.1 之前的 hash 保持一致。
        """
        data = {
            "provider": self.provider,
            "model_name": stable_model_identifier(self.model_name),
            "model_revision": self.model_revision or REVISION_UNKNOWN,
            "dimension": self.dimension,
            "normalize_embeddings": bool(self.normalize_embeddings),
            "pooling_mode": self.pooling_mode or POOLING_UNKNOWN,
            "cache_schema_version": self.cache_schema_version,
        }
        endpoint = stable_endpoint_identifier(self.endpoint)
        if endpoint:
            data["endpoint"] = endpoint
        return data

    def fingerprint_hash(self) -> str:
        return _sha256(canonical_json(self.to_canonical_dict()))

    def cache_key(self, embedding_input_text: str) -> str:
        """§十五 cache key：只依 fingerprint 與實際 embedding 文字。"""
        payload = _SEP.join(
            [
                CACHE_KEY_ALGO_VERSION,
                self.cache_schema_version,
                self.fingerprint_hash(),
                text_sha256(embedding_input_text),
            ]
        )
        return _sha256(payload)

    # ------------------------------------------------------------------
    @classmethod
    def from_service(
        cls,
        embedding: Any,
        *,
        normalize_embeddings: bool = True,
        provider: Optional[str] = None,
        cache_schema_version: str = CACHE_SCHEMA_VERSION,
    ) -> "EmbeddingFingerprint":
        """由 EmbeddingService 建立 fingerprint（best-effort 讀 revision / pooling）。

        ``provider`` 未明確指定時取 service 的 ``provider`` 屬性；service 未宣告則記為
        ``unknown``（不再假設為 sentence_transformers）。``endpoint`` 取 service 的
        ``base_url`` 並去除帳密。外部 API 無法取得 revision / pooling → 誠實記為 ``unknown``
        （§十四.3：不假裝已 pin）。
        """
        return cls(
            provider=provider or getattr(embedding, "provider", None) or PROVIDER_UNKNOWN,
            model_name=getattr(embedding, "model_name", ""),
            model_revision=_read_revision(embedding),
            dimension=int(embedding.dimension),
            normalize_embeddings=normalize_embeddings,
            pooling_mode=_read_pooling(embedding),
            cache_schema_version=cache_schema_version,
            endpoint=stable_endpoint_identifier(getattr(embedding, "base_url", "") or ""),
        )


def _read_revision(embedding: Any) -> str:
    """best-effort 取得 model revision；取不到即 ``unknown``（§十四.3）。"""
    explicit = getattr(embedding, "model_revision", None)
    if explicit:
        return str(explicit)
    model = getattr(embedding, "_model", None)
    for attr in ("model_card_data", "config"):
        obj = getattr(model, attr, None)
        rev = getattr(obj, "base_model_revision", None) or getattr(obj, "_commit_hash", None)
        if rev:
            return str(rev)
    return REVISION_UNKNOWN


def _read_pooling(embedding: Any) -> str:
    """best-effort 取得 pooling mode；取不到即 ``unknown``。"""
    explicit = getattr(embedding, "pooling_mode", None)
    if explicit:
        return str(explicit)
    model = getattr(embedding, "_model", None)
    try:
        for module in model.modules():  # type: ignore[union-attr]
            name = type(module).__name__
            if name == "Pooling" and hasattr(module, "get_pooling_mode_str"):
                return str(module.get_pooling_mode_str())
    except Exception:  # noqa: BLE001 - 取不到即 unknown
        pass
    return POOLING_UNKNOWN


def make_fingerprint(
    *,
    provider: str,
    model_name: str,
    model_revision: Optional[str],
    dimension: int,
    normalize_embeddings: bool,
    pooling_mode: Optional[str],
    cache_schema_version: str = CACHE_SCHEMA_VERSION,
    endpoint: str = "",
) -> EmbeddingFingerprint:
    """明確欄位建立 fingerprint（供單元測試不載入模型）。"""
    return EmbeddingFingerprint(
        provider=provider,
        model_name=model_name,
        model_revision=model_revision or REVISION_UNKNOWN,
        dimension=dimension,
        normalize_embeddings=normalize_embeddings,
        pooling_mode=pooling_mode or POOLING_UNKNOWN,
        cache_schema_version=cache_schema_version,
        endpoint=endpoint,
    )
