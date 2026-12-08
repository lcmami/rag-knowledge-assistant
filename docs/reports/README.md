# Reports — Historical Evidence

> 本目錄只存放**受版控的歷史證據**：被 README / design / 歷史文件引用、且目前 `main` 已無法重現
> 相同數值的結果快照，以及人工整理的結論報告。依產生時的版本分子目錄。
>
> **每次執行產生的 runtime 產物不放這裡**：一律輸出至 gitignored 的 `evaluation/runs/`
> （以及 `evaluation/searches/`、`reviews/`、`deployments/`、`cache/` 等），不進版控。
> 評估腳本**不會**覆寫本目錄的任何檔案。

## 為什麼這些結果無法在目前 `main` 重現

本目錄**所有**報告（v1.0 至 v1.3 之前，含 MOJ 法規 corpus 報告）產生時，程式碼的 Embedding 為
**本機 sentence-transformers**；v1.3 起改為外部 OpenAI-compatible API，`count_tokens` 也改為字元數近似。
因此檢索分數、延遲與 token 統計在目前 `main` 重新執行都會得到不同結果；延遲數字另含當時的單機硬體條件。
要對照原始環境，請切回各報告記載的 commit / tag。

各報告記錄的 Embedding 模型：

| 報告 | Embedding 模型 |
| --- | --- |
| v1.0 檢索評估、v1.1 baseline、v1.2.1 rerank quality | 報告內記載為 `BAAI/bge-small-zh-v1.5`（512 維） |
| v1.2.1 rerank latency R0 | 報告未記錄；產生腳本（commit `4be5d7e`）固定使用 `BAAI/bge-small-zh-v1.5` |
| v1.2.1 rerank latency R2、MOJ corpus（pilot / challenge） | **報告未記錄**（程式當時預設為 `BAAI/bge-small-zh-v1.5`，但實際執行設定**未知**） |

v1.3.1 整理時只補上本說明與各報告開頭的出處註記，**未重新量測、未改寫任何數值**。

## Generated snapshots（腳本產生，作為歷史證據保存）

| 檔案 | 產生腳本（現預設輸出至 `evaluation/runs/`） | 版本 / 來源 | 主要引用處 |
| --- | --- | --- | --- |
| [v1.0/retrieval-eval-v1.0.json](v1.0/retrieval-eval-v1.0.json)（原 `results.json`） | `evaluation/evaluate_retrieval.py` | v1.0 檢索評估（20 題；commit `32a1dee`，tag `v1.0-rag-mvp`） | README、[v1.0 runtime verification](../history/v1.0/runtime-verification.md) |
| [v1.1/baseline-v1.1.md](v1.1/baseline-v1.1.md) / [.json](v1.1/baseline-v1.1.json) | `evaluation/generate_baseline.py` | v1.1 Slice 0 baseline（15 題；commit `98884e9`）；`slice5` config 的 hard constraint 門檻由此推導 | README、[testing](../testing.md) |
| [v1.2.1/rerank-latency-baseline-v1.2.1.md](v1.2.1/rerank-latency-baseline-v1.2.1.md) / [.json](v1.2.1/rerank-latency-baseline-v1.2.1.json) | `scripts/archive/v1.2.1/derive_rerank_latency_budget.py` | v1.2.1 Slice R0：prerequisite gates + provisional budget | [rerank design](../design/v1.2.1-rerank-design.md)、[runbook](../history/v1.2.1/rerank-runbook.md) |
| [v1.2.1/rerank-end-to-end-latency-v1.2.1.md](v1.2.1/rerank-end-to-end-latency-v1.2.1.md) / [.json](v1.2.1/rerank-end-to-end-latency-v1.2.1.json) | `scripts/archive/v1.2.1/measure_rerank_end_to_end_latency.py` | v1.2.1 Slice R2：實測 end-to-end latency（commit `4be5d7e`） | [rerank design](../design/v1.2.1-rerank-design.md)、[runbook](../history/v1.2.1/rerank-runbook.md) |

快照內容維持產生當時的原樣（包含其中記錄的舊路徑字串，例如 `evaluation/results.json`、
`docs/reports/...`），僅修正 Markdown 相對連結。`v1.0/retrieval-eval-v1.0.json` 與 `v1.1/baseline-v1.1.json`
是**不同**的評估（題庫、題數、threshold、top_k 與產生腳本皆不同），不是重複檔案。

## Curated reports（人工整理的結論報告）

| 檔案 | 產生方式 | 內容 |
| --- | --- | --- |
| [v1.2.1/rerank-quality-evaluation-v1.2.1.md](v1.2.1/rerank-quality-evaluation-v1.2.1.md) | 整理自 `evaluation.v11.search.cli` 的 R3 search 輸出（原始輸出位於 gitignored 的 `evaluation/searches/`，僅存在產生者本機） | v1.2.1 Slice R3：Cross-Encoder rerank 品質比較與 deterministic gate 結論 |
| [pre-v1.3-corpus/corpus-moj-law-pilot-report.md](pre-v1.3-corpus/corpus-moj-law-pilot-report.md) | `python -m evaluation.corpus.cli stats` + 人工 sanity probe（2026-08-31） | 外部法規 corpus Slice D：pcode-first pilot（NOT YET SUITABLE） |
| [pre-v1.3-corpus/corpus-moj-law-challenge-report.md](pre-v1.3-corpus/corpus-moj-law-challenge-report.md) | 同上（2026-08-31） | 外部法規 corpus Slice D2：confusability-enriched challenge corpus（SUITABLE） |

## 不屬於本目錄的東西

- **評估輸入**（datasets、corpus、fixtures、configs）：維持在 `evaluation/`、`sample_docs/` 原位。
  其路徑參與 `corpus_hash` / `search_config_hash`，用於 resume、deployment eligibility 與
  review publish 的一致性驗證，**不得搬移**。
- **Runtime 產物**：`evaluation/runs/` 等 gitignored 目錄。
- **v1.3 之後的驗收紀錄**：屬軟體功能驗收而非實驗數據，見 [docs/history/](../history/)。
