# 文件索引

文件依用途分為五類。**目前版本（v1.3.1）的行為以「目前文件」為準**；其他類別保留當時的設計、計畫與量測結果，
內容不隨程式更新，開頭會標註狀態。

## 目前文件（current）

| 文件 | 內容 |
| --- | --- |
| [../README.md](../README.md) | 專案介紹、Quick Start、結果摘要 |
| [deployment.md](deployment.md) | Docker / `deploy.sh` / 本機 venv 部署、Linux 與 Windows 設定、自 v1.3.0 升級 |
| [api-reference.md](api-reference.md) | HTTP API、錯誤碼、`/ready` 檢查 |
| [developer-guide.md](developer-guide.md) | 開發環境、環境變數、專案結構、評估 CLI |
| [testing.md](testing.md) | 測試分層、marker、前置條件、CI |
| [known-limitations.md](known-limitations.md) | 依版本整理的已知限制 |
| [../CHANGELOG.md](../CHANGELOG.md) | 版本變更紀錄 |
| [../THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) | 第三方資料與套件授權 |

## 設計（design）

描述已實作功能的設計決策。程式行為若與設計不同，以程式與目前文件為準。

| 文件 | 版本 |
| --- | --- |
| [design/v1.1-retrieval-optimizer-requirements.md](design/v1.1-retrieval-optimizer-requirements.md) | v1.1 Retrieval Optimizer 需求 |
| [design/v1.1-retrieval-optimizer-architecture.md](design/v1.1-retrieval-optimizer-architecture.md) | v1.1 Retrieval Optimizer 架構 |
| [design/v1.2-agent-design.md](design/v1.2-agent-design.md) | v1.2 Optimization Agent |
| [design/v1.2.1-rerank-design.md](design/v1.2.1-rerank-design.md) | v1.2.1 離線 Cross-Encoder rerank |
| [design/corpus-moj-law-ingestion.md](design/corpus-moj-law-ingestion.md) | 外部語料（法務部全國法規資料庫）擷取 pipeline |

## 計畫（plans）

尚未執行或部分執行的計畫。

| 文件 | 狀態 |
| --- | --- |
| [plans/legal-hard-holdout-plan.md](plans/legal-hard-holdout-plan.md) | 法規 hard holdout 評估計畫；未執行 |

## 歷史紀錄（history）

當時的規格、執行計畫與驗收紀錄，**凍結不再更新**。其中的指令、路徑與設定可能已不適用目前版本。

| 文件 | 內容 |
| --- | --- |
| [history/v1.0/project-spec.md](history/v1.0/project-spec.md) | v1.0 原始專案規格（已移除與產品無關的個人說明） |
| [history/v1.0/runtime-verification.md](history/v1.0/runtime-verification.md) | v1.0 執行期驗收 |
| [history/v1.1/retrieval-optimizer-plan.md](history/v1.1/retrieval-optimizer-plan.md) | v1.1 實作計畫 |
| [history/v1.2/runtime-acceptance.md](history/v1.2/runtime-acceptance.md) | v1.2 Agent 驗收 |
| [history/v1.2.1/rerank-runbook.md](history/v1.2.1/rerank-runbook.md) | v1.2.1 rerank 實驗 runbook |
| [history/v1.3/runtime-verification-v1.3.0.md](history/v1.3/runtime-verification-v1.3.0.md) | v1.3.0 外部 Embedding API 驗收 |
| [history/v1.3/acceptance-v1.3.1.md](history/v1.3/acceptance-v1.3.1.md) | v1.3.1 乾淨環境驗收與自 v1.3.0 升級驗證 |
| [history/v1.3/release-notes-v1.3.1.md](history/v1.3/release-notes-v1.3.1.md) | v1.3.1 Release Notes |

## 評估報告（reports）

見 [reports/README.md](reports/README.md)：各報告使用的 Embedding 模型、產生方式，以及為什麼無法在目前 `main` 重現。

## 截圖

| 目錄 | 內容 |
| --- | --- |
| [`screenshots/v1.3.1/`](screenshots/README.md) | **目前 README 使用的截圖**（v1.3.1 介面）；`real-*` 為真實 Provider 執行、`demo-*` 為 demo fixture，擷取環境與重現方式見 [screenshots/README.md](screenshots/README.md) |
| `history/v1.0/screenshots/` | 歷史：v1.0 RAG 示範畫面（首頁、上傳、檢索、拒答、真實 RAG 回答） |
| `history/v1.1/screenshots/` | 歷史：Retrieval Optimizer 管理介面（v1.3.1 修正子分頁樣式後以 demo fixture 擷取；當時位於 `screenshots/v1.1/`） |

歷史截圖不再作為首頁展示圖片；歷史驗收紀錄中提到的 `docs/screenshots/v1.0/`、`v1.1/` 已移至上表的 `history/` 路徑。
