"""v1.2 Optimizer Grid Runner 測試（v1.3.1：由 standalone script 改為 pytest 測試）。

v1.3.0 時本檔只有 ``main()``（``__main__`` 執行），pytest 收集到 0 個測試，
README 所列的 Grid Optimizer 實際沒有回歸保護。

目的：確認 :func:`evaluation.v12.optimizer.runner.run_grid_candidates` 能：
1. 在**既有** baseline index 上跑多個 candidate（不重建 chunk / embedding / collection）。
2. 對每個 candidate 產出 MRR 等既有 metric。
3. GridCandidateGenerator 自動跳過與 baseline 完全相同的 candidate。

限制：
- 使用 :class:`FakeTrialServiceProvider`（不連 Qdrant、不載 BGE、不呼叫 LLM）。
- 不執行完整 SciFact benchmark；只取 tune 前 10 個 cases。
- search space 固定為 ``top_k=[5,7]`` × ``score_threshold=[0.45,0.55]``。
- baseline 為 ``(top_k=5, score_threshold=0.55)``（與 v12-agent-scifact.json 一致），
  故 generator 會自動跳過該組 → 預期 3 個 candidate。

執行：
    pytest tests/unit/test_v12_optimizer_grid_smoke.py
"""
from __future__ import annotations

import json
import os

import pytest

from evaluation.v11.case_schema import parse_dataset
from evaluation.v11.retrieval.config import RetrievalConfig
from evaluation.v11.retrieval_metrics import IndexChunk, RankedResult
from evaluation.v11.run_models import TrialConfig
from evaluation.v11.trial_runner import IndexOutcome
from evaluation.v12.optimizer.grid import GridCandidateGenerator
from evaluation.v12.optimizer.runner import run_grid_candidates
from tests.unit.v11_fakes import FakeTrialServiceProvider

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCIFACT_CASES_PATH = os.path.join(
    ROOT, "evaluation", "datasets", "scifact_agent", "cases-v1.json"
)
COLLECTION_NAME = "optimizer_smoke_baseline_index"


def _make_baseline_trial() -> TrialConfig:
    """Baseline 對齊 v12-agent-scifact.json 的 retrieval_config。"""
    baseline_rc = RetrievalConfig.from_raw(
        {
            "strategy": "dense",
            "top_k": 5,
            "score_threshold": 0.55,
            "candidate_multiplier": 3,
            "candidate_cap": 50,
        }
    )
    return TrialConfig(
        trial_name="baseline-dense",
        chunk_config={"strategy": "current"},
        retrieval=baseline_rc.to_canonical_dict(),
    )


def _make_index_universe(n: int = 20) -> list[IndexChunk]:
    """Fake index universe（每個 chunk 帶 provenance 供 NDCG 計算）。"""
    return [
        IndexChunk(
            document_id=f"doc-{i}",
            document_sha256=f"sha-{i}",
            chunk_index=i,
            text=f"chunk text {i}",
            page=None,
            section=f"S{i}",
            provenance_spans=[
                {
                    "document_sha256": f"sha-{i}",
                    "canonical_text_version": "v1",
                    "loader_version": "v1",
                    "page": None,
                    "section": f"S{i}",
                    "paragraph_index": 0,
                    "offset_scope": "document",
                    "char_start": 0,
                    "char_end": 100,
                }
            ],
            identifiers=[],
            canonical_text_version="v1",
        )
        for i in range(n)
    ]


def _make_results_for(trial_name: str, collection: str, question: str) -> list[RankedResult]:
    """腳本化檢索結果：固定 5 筆,score 隨 trial_name 變化以模擬不同 candidate。"""
    # 用 trial_name 末段的 hash 當作 score 偏移,讓不同 candidate 拿到不同結果。
    seed = sum(ord(c) for c in trial_name) % 7
    return [
        RankedResult(
            rank=r + 1,
            document_id=f"doc-{(r + seed) % 20}",
            document_sha256=f"sha-{(r + seed) % 20}",
            filename=f"doc-{(r + seed) % 20}.md",
            section=f"S{(r + seed) % 20}",
            page=None,
            chunk_index=(r + seed) % 20,
            score=round(0.9 - r * 0.05 - seed * 0.01, 4),
            text=f"chunk text {(r + seed) % 20}",
            provenance_spans=[
                {
                    "document_sha256": f"sha-{(r + seed) % 20}",
                    "canonical_text_version": "v1",
                    "loader_version": "v1",
                    "page": None,
                    "section": f"S{(r + seed) % 20}",
                    "paragraph_index": 0,
                    "offset_scope": "document",
                    "char_start": 0,
                    "char_end": 100,
                }
            ],
            identifiers=[],
            canonical_text_version="v1",
        )
        for r in range(5)
    ]


def _load_tune_cases(limit: int = 10) -> list:
    """載入 SciFact tune 前 N 個 cases（不跑完整 benchmark）。"""
    with open(SCIFACT_CASES_PATH, encoding="utf-8") as f:
        raw = json.load(f)
    dataset = parse_dataset(raw)
    tune_cases = [c for c in dataset.cases if c.split == "tune"]
    return tune_cases[:limit]


BASELINE_RC = {
    "strategy": "dense",
    "top_k": 5,
    "score_threshold": 0.55,
    "candidate_multiplier": 3,
    "candidate_cap": 50,
}
SEARCH_SPACE = {"top_k": [5, 7], "score_threshold": [0.45, 0.55]}


# --------------------------------------------------------------------------
# GridCandidateGenerator
# --------------------------------------------------------------------------
def test_generator_yields_cartesian_product_without_baseline():
    baseline = RetrievalConfig.from_raw(BASELINE_RC)
    combos = {(c.top_k, c.score_threshold) for c in GridCandidateGenerator().generate(baseline, SEARCH_SPACE)}
    assert combos == {(5, 0.45), (7, 0.45), (7, 0.55)}


def test_generator_missing_dimension_uses_baseline_value():
    baseline = RetrievalConfig.from_raw(BASELINE_RC)
    out = list(GridCandidateGenerator().generate(baseline, {"top_k": [3, 5]}))
    assert [(c.top_k, c.score_threshold) for c in out] == [(3, 0.55)]


def test_generator_empty_search_space_yields_nothing():
    baseline = RetrievalConfig.from_raw(BASELINE_RC)
    assert list(GridCandidateGenerator().generate(baseline, {})) == []


def test_generator_preserves_other_fields_and_does_not_mutate_baseline():
    baseline = RetrievalConfig.from_raw(BASELINE_RC)
    before = baseline.to_canonical_dict()
    for cand in GridCandidateGenerator().generate(baseline, SEARCH_SPACE):
        d, b = cand.to_canonical_dict(), baseline.to_canonical_dict()
        for key in set(b) - {"top_k", "score_threshold"}:
            assert d[key] == b[key], key
    assert baseline.to_canonical_dict() == before


# --------------------------------------------------------------------------
# run_grid_candidates（FakeTrialServiceProvider；不連 Qdrant / Embedding / LLM）
# --------------------------------------------------------------------------
@pytest.fixture
def grid_run():
    baseline_trial = _make_baseline_trial()
    cases = _load_tune_cases(limit=10)
    index_universe = _make_index_universe(n=20)
    provider = FakeTrialServiceProvider(
        point_count=len(index_universe),
        results_for=_make_results_for,
        universe_for=lambda c, _c: index_universe,
    )
    idx = provider.build_index(COLLECTION_NAME, baseline_trial, files=[])
    assert isinstance(idx, IndexOutcome)
    universe = provider.index_manifest(COLLECTION_NAME)
    outcomes = run_grid_candidates(
        baseline_trial=baseline_trial,
        collection_name=COLLECTION_NAME,
        provider=provider,
        cases=cases,
        index_universe=universe,
        search_space=SEARCH_SPACE,
    )
    return provider, cases, outcomes


def test_tune_cases_are_loaded():
    cases = _load_tune_cases(limit=10)
    assert len(cases) == 10
    assert all(c.split == "tune" for c in cases)


def test_runner_skips_baseline_and_evaluates_three_candidates(grid_run):
    _, _, outcomes = grid_run
    combos = {(o.retrieval_config["top_k"], o.retrieval_config["score_threshold"]) for o in outcomes}
    assert combos == {(5, 0.45), (7, 0.45), (7, 0.55)}


def test_runner_reuses_existing_index(grid_run):
    provider, _, _ = grid_run
    assert provider.build_calls == ["baseline-dense"]


def test_runner_reports_existing_metrics_for_each_candidate(grid_run):
    _, _, outcomes = grid_run
    for outcome in outcomes:
        names = {m.metric_name for m in outcome.metrics}
        assert "mrr" in names
        mrr = next(m for m in outcome.metrics if m.metric_name == "mrr")
        assert mrr.value is None or 0.0 <= mrr.value <= 1.0


def test_runner_candidate_hashes_are_unique_and_stable(grid_run):
    _, _, outcomes = grid_run
    hashes = [o.candidate_hash for o in outcomes]
    assert len(set(hashes)) == len(hashes)
    provider2 = FakeTrialServiceProvider(
        point_count=20,
        results_for=_make_results_for,
        universe_for=lambda c, _c: _make_index_universe(20),
    )
    provider2.build_index(COLLECTION_NAME, _make_baseline_trial(), files=[])
    again = run_grid_candidates(
        baseline_trial=_make_baseline_trial(),
        collection_name=COLLECTION_NAME,
        provider=provider2,
        cases=_load_tune_cases(limit=10),
        index_universe=provider2.index_manifest(COLLECTION_NAME),
        search_space=SEARCH_SPACE,
    )
    assert [o.candidate_hash for o in again] == hashes


def test_runner_accepts_injected_generator(grid_run):
    provider, cases, _ = grid_run

    class OnlyOne:
        def generate(self, baseline, search_space):
            yield RetrievalConfig.from_raw({**BASELINE_RC, "top_k": 9})

    outcomes = run_grid_candidates(
        baseline_trial=_make_baseline_trial(),
        collection_name=COLLECTION_NAME,
        provider=provider,
        cases=cases,
        index_universe=provider.index_manifest(COLLECTION_NAME),
        search_space=SEARCH_SPACE,
        candidate_generator=OnlyOne(),
    )
    assert [o.retrieval_config["top_k"] for o in outcomes] == [9]
