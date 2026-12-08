# v1.3 Runtime Verification（v1.3.0 封版）

> **歷史紀錄（v1.3.0 封版驗收）**。v1.3.1 修正了本次驗收未涵蓋的缺陷：`.env.example` 原樣複製時
> `EMBEDDING_DIMENSION=`（空字串）會讓設定驗證失敗、API 無法啟動 —— 因此本文「Embedding 未設定時
> API 仍可啟動」的結論在 v1.3.0 只對「變數缺漏或設為 0」成立。v1.3.1 的修正與驗收見
> [acceptance-v1.3.1.md](acceptance-v1.3.1.md) 與 [CHANGELOG](../../../CHANGELOG.md)。本文其餘內容與數值未修改。

> 驗證日期：2026-12-06（測試替身輪）、2026-12-07（真實 Provider 輪） · 分支：`chore/v1.3.0-release`
> 定位：**軟體功能封版驗收**，不是模型效能評估。驗證的是「外部 OpenAI-compatible Embedding API」
> 架構的呼叫、設定生效、成功路徑、異常處理與相依解耦；**不**重新量化或比較歷史 Baseline，
> 也**不**比較 Embedding 模型之間的檢索品質。

本次驗收分兩輪：

| 輪次 | Embedding 端點 | 用途 |
| --- | --- | --- |
| A. 測試替身輪（§2–§7） | 自寫 OpenAI-compatible 替身 | 刻意製造維度不一致、上游 500、維度切換等真實 Provider 難以穩定重現的情境 |
| B. 真實 Provider 輪（§8–§11） | 第三方 Provider：本機 Ollama + `bge-m3` | 以真實語意向量驗證完整 RAG 成功路徑、重跑 Integration／LLM／Rerank 整合測試 |

## 1. 驗證環境

| 元件 | 版本／設定 |
| --- | --- |
| API | `docker compose build` 產生的 image（Python 3.12-slim），1.3 GB |
| Qdrant | `qdrant/qdrant:latest`（實測 v1.20.3），compose 服務 |
| Embedding（A 輪） | **OpenAI-compatible 測試替身**（見 §2），經真實 HTTP 由 `openai` SDK 呼叫 |
| Embedding（B 輪） | **Ollama 0.40.16**（Windows 主機）`/v1/embeddings`，模型 `bge-m3`（1024 維），見 §8 |
| LLM | Groq OpenAI-compatible API，`openai/gpt-oss-20b`（2026-12-07 確認在 Groq 模型清單內） |
| Reranker（B 輪） | `BAAI/bge-reranker-base`，revision `2cfc18c9415c912f9d8155881c133215df768a70`（與 R0 鎖定值相同） |
| 設定方式 | 以 compose override／process 環境變數覆寫；**未修改 `.env`** 與專案設定檔 |

---

## A. 測試替身輪

## 2. Embedding 端點說明

A 輪 Embedding 使用自寫的 **OpenAI-compatible `/v1/embeddings` 測試替身**（Python 標準函式庫，
以專案 image 在 compose 網路上執行，不進版控）：

- 依 URL 決定行為：`/dim/<n>/v1` 回傳 n 維向量；`/fail/v1` 回傳 HTTP 500。
- 向量為字元 bigram 雜湊計數，具詞彙相似度但**不具語意能力**。
- 記錄每次請求的 `model`、input 數與是否帶 `Authorization: Bearer`。

選擇理由：替身可**刻意**產生維度不一致與上游失敗，這是真實 Provider 無法穩定重現的；
真實 Provider 的成功路徑另見 B 輪。

## 3. 相依解耦

| 檢查 | 結果 |
| --- | --- |
| `app/` 原始碼 import torch／transformers／sentence-transformers | 無 |
| 載入 `app.main` 與 admin API 延遲 import 路徑後的 `sys.modules` | 無上述模組 |
| Docker image 內是否安裝 | **未安裝**（`find_spec` 皆為 None；B 輪重建 image 後再次確認） |
| 乾淨 venv 只裝 `.[dev]` 跑 unit | 1216 passed、6 skipped（需 torch 的 reranker 契約測試） |
| `pip install ".[rerank]"` 解析 | 可解析（sentence-transformers 6.3.0 等） |
| 含 `[rerank]` 的 venv：rerank 相關 unit | 119 passed |

## 4. 成功路徑（替身，維度 512）

| 步驟 | 結果 |
| --- | --- |
| 上傳 5 份範例文件（md／txt／pdf） | 皆 `201`、`status=indexed`，共 20 chunks |
| `/ready` | `200 ready`，`embedding: "loaded"`、`collection: "ok"` |
| Embedding 呼叫 | 帶入設定的 `EMBEDDING_MODEL` 與 Bearer key；Query 加 instruction、Document 不加（unit 驗證） |
| Retrieve「設備出現 E102 警報時，應該如何處理？」 | Top-1 為 `equipment_alarm_manual.md#E102 感測器通訊異常` |
| Query（同上） | `200`，LLM 依文件回答處理步驟，引用 `[S1]`，`[S1]` 對應回傳 sources |
| Query「E101 電源模組異常時，現場人員第一步要做什麼？」 | `200`，回答並引用 `[S1]`，對應正確 |

## 5. 設定生效與異常處理

| 情境 | 設定 | 結果 |
| --- | --- | --- |
| Threshold 生效 | 門檻 0.0 → E102 top-1 分數 0.244；無關問題最高 0.202 | 門檻 0.55：全部拒答；門檻 0.22：E102 保留 1 筆，無關問題 0 筆 |
| 第一層拒答（threshold） | 「台灣的首都是哪裡？」「CX-500 的市場售價是多少？」 | `200` 固定拒答句、`sources=[]`，log 記錄**未呼叫 LLM** |
| 第二層拒答（semantic） | 「E102 感測器通訊異常的維修費用是多少錢？」（通過門檻、文件無答案） | `200` 拒答，log：`第二層拒答（semantic）：LLM 判定 Context 無答案` |
| 維度不一致 | 設定 512，API 回 384 | retrieve 與上傳皆 `500 EMBEDDING_ERROR`，`details={"expected":512,"actual":384}` |
| Embedding API 失敗 | API 回 500 | `500 EMBEDDING_ERROR`，`details={"error_type":"InternalServerError"}`，未外洩上游訊息 |
| Embedding 完全未設定 | 無 `EMBEDDING_*` | API **可啟動**；`/ready` `503`、`embedding: "not_configured"`；indexing／檢索 `500 EMBEDDING_ERROR` |
| LLM 未設定 | Embedding 正常 | `/api/query` `503 LLM_NOT_CONFIGURED`；`/api/retrieve` 正常；`/ready` `503`、`llm_config: "error"` |
| LLM Provider 錯誤 | 已下架的模型名稱（Groq 回 404） | `502 LLM_SERVICE_ERROR`，未外洩 Provider 細節 |
| 輸入驗證 | 空白 question／`top_k` 超過上限 | `422`／`422` |
| 不支援格式 | `.exe` | `415 UNSUPPORTED_FILE_TYPE` |
| 重複上傳 | 相同內容 | `409 DUPLICATE_DOCUMENT` |
| 刪除 | 既有／不存在 | `204`／`404 DOCUMENT_NOT_FOUND` |

## 6. 維度可配置性

| 情境 | 結果 |
| --- | --- |
| `EMBEDDING_DIMENSION=1024`，新 collection | 建立 size=1024 的 collection，5 份文件 indexing 成功（20 points） |
| `EMBEDDING_DIMENSION=256`，新 collection | 建立 size=256 的 collection，indexing 成功（20 points） |
| 既有 512 維 collection，設定改為 1024 | API **拒絕啟動**：`CollectionMismatchError：Qdrant Collection 向量維度與目前模型不符，需重新 indexing。`（刻意的 fail-fast，不默默重建） |

不同維度下的檢索排名差異來自測試替身的雜湊碰撞，屬替身品質，**不列入**本次驗收。

## 7. 本輪修正的缺陷

| 缺陷 | 修正前 | 修正後 |
| --- | --- | --- |
| 未設定 `EMBEDDING_DIMENSION` 時 API 無法啟動 | lifespan 以維度 0 建立 collection，Qdrant 回 400，exit 3 | Embedding 未完整設定時略過 collection 檢查並記錄 warning，API 可啟動 |
| `/ready` 未反映 Embedding 設定 | 未設定時仍回 `embedding: "loaded"`、200 | 回 `embedding: "not_configured"`、503；已設定時維持 `"loaded"`（相容 §19.2） |

修正位置：`app/services/embedding_service.py`（`configured` 屬性）、`app/dependencies.py`、
`app/api/health.py`；回歸測試 `tests/unit/test_embedding_config_readiness.py`（14 項，其中 6 項在
修正前失敗）。

---

## B. 真實 Provider 輪

## 8. Provider 選擇與設定

選用**本機 Ollama**（第三方獨立部署的 OpenAI-compatible 服務）搭配 `bge-m3`：
不需帳號、金鑰或費用，模型約 1.2 GB、CPU／一般 GPU 即可執行，且支援中文。
選擇依據是設定簡單與成本，**不是**檢索品質；未與其他模型比較。

```text
EMBEDDING_BASE_URL=http://host.docker.internal:11434/v1   # 容器內；本機 pytest 用 http://localhost:11434/v1
EMBEDDING_API_KEY=ollama                                   # Ollama 不驗證，但 v1.3 規定必填
EMBEDDING_MODEL=bge-m3
EMBEDDING_DIMENSION=1024
EMBEDDING_QUERY_INSTRUCTION=                               # bge-m3 不需 query instruction
```

以上以 compose override（容器）與 process 環境變數（pytest）提供，`.env` 未修改。

## 9. 完整 RAG 成功路徑（Docker API + Ollama + Groq）

| 步驟 | 結果 |
| --- | --- |
| API 啟動 | 建立 `factory_knowledge`（size=1024、Cosine）；`/ready` `200`，五項皆 ok／loaded |
| 上傳 5 份範例文件（md／txt／pdf） | 皆 `201`、`status=indexed`，共 20 chunks／20 points |
| Retrieve「設備出現 E102 警報時，應該如何處理？」 | Top-1 `equipment_alarm_manual.md#E102 感測器通訊異常`（0.742） |
| Retrieve「E101 電源模組異常時，…第一步要做什麼？」 | Top-1 `equipment_alarm_manual.md#E101 電源模組異常`（0.738） |
| Query E102 | `200`，依文件列出排除步驟，引用 `[S1][S2][S5]`，三者皆在回傳 sources 中（含 PDF） |
| Query E101 | `200`，回答「確認總電源開關、檢查 UPS 是否切換至旁路模式」，引用 `[S1][S2]`，對應正確 |
| 第一層拒答 | 「台灣的首都是哪裡？」「CX-500 的市場售價是多少？」：無 chunk 通過門檻，固定拒答句、`sources=[]`，log 記錄未呼叫 LLM |
| 第二層拒答 | 「E102 感測器通訊異常的維修費用是多少錢？」：通過門檻（0.675），LLM 判定 Context 無答案，log `第二層拒答（semantic）` |

門檻沿用 `RETRIEVAL_SCORE_THRESHOLD=0.55`。上表只表示此設定下流程正確，**不代表** 0.55 已對
`bge-m3` 校準。

## 10. `/ready` 語意（外部 Embedding API 架構）

| 情境 | `/ready` | 實際請求 |
| --- | --- | --- |
| `EMBEDDING_*` 完整、Ollama 可連線 | `200`，`embedding: "loaded"` | 正常 |
| `EMBEDDING_*` 完整、端點不可連線（埠號改為無服務的 11999） | `200`，`embedding: "loaded"` | retrieve／上傳皆 `500 EMBEDDING_ERROR`，`details={"error_type":"APIConnectionError"}`；上傳的文件記為 `status=failed`，Qdrant 無部分寫入 |
| `EMBEDDING_*` 任一缺漏 | `503`，`embedding: "not_configured"` | `500 EMBEDDING_ERROR`（§5） |

結論：v1.3 起 `checks.embedding` 檢查的是**設定完整性**（base_url／api_key／dimension），與
`llm_config` 相同層級；**不**代表外部服務當下可用。值仍為 `"loaded"` 是為了相容 PROJECT_SPEC §19.2
的回應格式，語意上應讀作「已設定」。服務可用性由實際的 indexing／檢索請求以 `EMBEDDING_ERROR`
回報。刻意**不**在 readiness probe 呼叫外部 Embedding API：probe 頻繁、託管 API 計費，且外部
服務短暫中斷不應讓 orchestrator 判定本服務不健康而重啟。

## 11. 整合測試（真實 Provider）

### 11.1 Non-LLM integration（59 項）

| 執行 | 前置狀態 | 結果 |
| --- | --- | --- |
| 第 1 次 | Qdrant volume 為空，API 未曾啟動（無 `factory_knowledge`） | 53 passed、6 failed |
| 第 2 次 | API 啟動並建立 `factory_knowledge`（§9）後 | 58 passed、1 failed、0 skipped |
| 第 3 次（最終） | 修正過時的 constraint 測試後 | **59 passed、0 failed、0 skipped** |

失敗分類：

| 測試 | 分類 | 說明 |
| --- | --- | --- |
| `test_baseline_evaluation::test_baseline_runs_and_records_ranks`、`test_chunking_cache_qdrant::test_slice3_smoke_end_to_end`、`test_identifier_aware_retrieval_qdrant` 2 項、`test_trial_runner_qdrant::test_trial_runner_end_to_end`（第 1 次） | **環境條件不足** | 測試斷言「正式 `factory_knowledge` 在執行後仍存在」以證明未觸碰正式資料，因此前提是該 collection 已存在（API 至少啟動過一次）。建立後全部通過。 |
| `test_optimizer_search_qdrant::test_v2_all_four_constraints_actually_computed_on_validation`（第 1、2 次失敗） | **測試未隨本版 config 同步（已修正）** | v1.3（`1635b0c`）自 `evaluation/configs/slice5-optimizer-smoke-v2.json` 刻意移除 `p95_latency_ceiling_ms`（hard constraint、objective、tie-breaker 一併移除；`tests/unit/test_dataset_coverage_v2.py` 亦斷言 v2 不含 p95），constraint 由 4 項變 3 項，測試仍斷言 `len(ce.results) == 4`。非程式缺陷、非模型品質。已改名為 `test_v2_all_three_constraints_actually_computed_on_validation`，明確比對三項名稱（非僅比對條數），其餘逐項可計算斷言不變；同步移除 fixture 中已無作用的 p95 放寬邏輯。 |

修正後三項 constraint 在 validation 的實際計算結果（兩個候選相同，皆 pass）：

| Constraint | 條件 | observed | sample_count |
| --- | --- | --- | --- |
| `exact_code_top1_floor` | `>= 0.75` | 1.0 | 1 |
| `unanswerable_false_positive_ceiling` | `<= 0.25` | 0.0 | 2 |
| `semantic_no_regression` | `>= 0.8`（baseline − 0.2） | 1.0 | 1 |

此表只證明三項皆實際計算，validation 樣本數極小，**不是**品質評估。

與 A 輪對照：A 輪 15 項「檢索品質斷言」失敗在真實語意向量下全部通過，確認它們屬於替身不具語意
所致，而非程式缺陷；A 輪 16 項因缺 rerank 模型快取而 skip 的測試，本輪預先快取模型後全部執行並通過。

### 11.2 Reranker（optional extra `[rerank]`）實際模型整合

`BAAI/bge-reranker-base` 預先下載到 HF cache（測試本身設定 `HF_HUB_OFFLINE=1`，永不下載）。

| 測試 | 結果 |
| --- | --- |
| `test_rerank_qdrant.py`（fingerprint 與 R0 鎖定值一致、raw logit 排序、window／tail、H3 安全不變量、cache hit/miss bit-identical、完整 trial run 持久化） | **9 passed** |
| `test_corpus_pipeline.py` 中需真實 embedding／reranker 的項目 | 全數 passed（含於 §11.1 的 58） |

確認 v1.3 將 `sentence-transformers`／`transformers` 移到 optional extra 後，安裝 `[rerank]` 的環境
rerank 功能與 R0 fingerprint 不變。未重新評估 rerank 效能。附帶觀察：`rerank_fingerprint.py` 讀取
`max_length` 時 sentence-transformers 6.3 發出 `DeprecationWarning`（改名為 `max_seq_length`），
不影響結果。

### 11.3 LLM integration（5 項）

`LLM_BASE_URL`／`LLM_API_KEY` 取自 `.env`，`LLM_MODEL=openai/gpt-oss-20b` 以 process 環境變數覆寫。

| 測試 | 結果 |
| --- | --- |
| `test_rag_llm_smoke.py`（4 項：`/ready`、可回答問題、threshold 拒答、semantic 拒答） | passed |
| `test_v12_agent_llm_smoke.py`（v1.2 Agent 真實 LLM proposal） | passed |
| 合計 | **5 passed** |

Groq 模型清單（2026-12-07）：`llama-3.3-70b-versatile` 已不存在；可用的 chat 模型包含
`openai/gpt-oss-20b`、`openai/gpt-oss-120b`、`qwen/qwen3.8-27b`。`gpt-oss` 為 reasoning model，
Groq 將推理內容放在獨立欄位，本輪所有回應的 `content` 皆未出現 `<think>`。

### 11.4 未執行

- **External API（6 項 `external_api`，MOJ 全國法規資料庫）**：本次封版未改動 external corpus client，
  依封版範圍列為未執行。
- **E2E**：本輪無前端／E2E 相關改動，沿用 2026-12-06 的 7 passed（見 [testing.md §1](../../testing.md#5-歷史v130-封版檢查實跑結果)）。

## 12. 未涵蓋與注意事項

1. **託管（雲端計費）Embedding API 未驗證**：B 輪為本機獨立部署的第三方服務（Ollama）。程式對任何
   OpenAI-compatible `/v1/embeddings` 端點走同一路徑；若需驗證特定託管 Provider，設定 `EMBEDDING_*`
   後重跑 §9 即可。
2. **門檻未重新校準**：`RETRIEVAL_SCORE_THRESHOLD=0.55` 是以 `bge-small-zh-v1.5` 校準的值；更換
   Embedding 模型後需依新模型重新設定。B 輪只確認門檻設定生效、流程正確。
3. **LLM 模型下架**：v1.0／v1.2 驗證所用的 Groq `llama-3.3-70b-versatile` 已不在 Groq 模型清單
   （呼叫回 404）。本機 `.env` 的 `LLM_MODEL` 仍是該值，需自行更新（本次驗收未修改 `.env`）。
4. **整合測試前置條件**：部分 optimizer／evaluation 整合測試要求正式 `factory_knowledge` 已存在
   （見 §11.1），在全新 Qdrant 上需先啟動 API 一次；準備步驟見 [testing.md §4.2](../../testing.md#42-integration)。
5. **`/ready` 不檢查外部服務可用性**（§10，刻意設計）。
6. 歷史 Baseline（v1.0–v1.2.1）是以本地 `BAAI/bge-small-zh-v1.5`（512 維、Cosine、門檻 0.55）量測，
   僅適用於該模型與當時的語料，**不得**與其他 Embedding 模型（含本輪 `bge-m3`）的結果直接比較。
