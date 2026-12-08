"""Retrieval-only API（規格 §19.6 / Phase 4 §5）。

POST /api/retrieve：直接執行檢索，不呼叫 LLM，供 evaluation 與獨立驗證使用。
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from app.core.config import Settings
from app.dependencies import get_retrieval_service, get_settings
from app.schemas.retrieve import RetrieveRequest, RetrieveResponse, RetrieveResultItem
from app.services.retrieval_service import RetrievalService

router = APIRouter(prefix="/api", tags=["retrieve"])


def max_question_chars(settings: Settings) -> int | None:
    """實際可被 embedding 的問題長度上限；設定本身無法容納任何問題時回 None。

    Embedding 輸入為 ``EMBEDDING_QUERY_INSTRUCTION + question``，上限為
    ``EMBEDDING_MAX_TOKENS``（v1.3 起以字元數近似 token 數）。
    """
    limit = settings.embedding_max_tokens - len(settings.embedding_query_instruction)
    return limit if limit > 0 else None


def validate_question_length(question: str, settings: Settings) -> None:
    """超過 embedding 輸入上限的問題回 422，而非進入 embedding 後才以 500 失敗。

    設定錯誤（instruction 已超過上限）屬伺服器端問題，不在此轉為 422，
    仍由 EmbeddingService 回報 EMBEDDING_ERROR。
    """
    limit = max_question_chars(settings)
    if limit is not None and len(question) > limit:
        raise HTTPException(
            status_code=422,
            detail=(
                f"question 長度不可超過 {limit} 字元"
                f"（EMBEDDING_MAX_TOKENS={settings.embedding_max_tokens}，"
                f"含 query instruction {len(settings.embedding_query_instruction)} 字元）。"
            ),
        )


@router.post("/retrieve", response_model=RetrieveResponse)
def retrieve(
    payload: RetrieveRequest,
    settings: Settings = Depends(get_settings),
    retrieval_service: RetrievalService = Depends(get_retrieval_service),
) -> RetrieveResponse:
    # top_k：未提供沿用設定預設；上限沿用設定（§5）。
    top_k = payload.top_k if payload.top_k is not None else settings.retrieval_default_top_k
    if top_k > settings.retrieval_max_top_k:
        raise HTTPException(
            status_code=422,
            detail=f"top_k 不可超過 {settings.retrieval_max_top_k}。",
        )
    validate_question_length(payload.question, settings)

    result = retrieval_service.retrieve(payload.question, top_k)
    return RetrieveResponse(
        results=[RetrieveResultItem.from_chunk(c) for c in result.results],
        retrieval_time_ms=result.retrieval_time_ms,
    )
