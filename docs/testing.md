# Testing

> 測試範圍、執行方式，以及**哪些數字是實際跑出來的、哪些只是收集到的測試數**。
> 語言：繁體中文。

## 1. 測試規模（v1.3）

```text
1222 unit tests           # 不需外部服務
70   integration          # 59 non-LLM + 5 llm_integration + 6 external_api（收集數）
7    Playwright E2E       # 需 Node.js + Chromium
```

### v1.3.0 封版檢查實跑結果

| 層級 | 環境 | 結果 |
| --- | --- | --- |
| Unit | 開發 venv（含 `[rerank]`：torch / sentence-transformers） | **1222 passed**（2026-12-07 重跑） |
| Unit | 乾淨 venv，只裝 `.[dev]`（無 torch，模擬 Docker image 相依） | **1216 passed, 6 skipped**（6 個需 torch 的 reranker 契約測試，標記 `requires_torch`） |
| Integration（59 non-LLM） | Docker Qdrant 1.20.3 + **真實 Embedding Provider**（Ollama `bge-m3`，1024 維）+ 已快取 `bge-reranker-base` | **59 passed、0 failed、0 skipped**（2026-12-07，修正過時測試後重跑） |
| Integration（5 llm_integration） | 同上 + Groq `openai/gpt-oss-20b` | **5 passed**（2026-12-07） |
| Integration（6 external_api） | — | **未執行**（本次封版未改動 external corpus client） |
| E2E（7） | Node.js 26 + Playwright Chromium，API 以 mock 隔離 | **7 passed**（2026-12-06） |

真實 Provider 輪的過程與分類（逐項見 [v1.3-runtime-verification.md §11](v1.3-runtime-verification.md#11-整合測試真實-provider)）：

- **過時測試（已修正）**：`test_v2_all_four_constraints_actually_computed_on_validation` 仍斷言 4 項 constraint，
  但 v1.3 已從 `slice5-optimizer-smoke-v2.json` 刻意移除 p95 latency constraint。已改為
  `test_v2_all_three_constraints_actually_computed_on_validation`，**明確比對三項 constraint 名稱**，並逐項確認
  `computable`、`observed_value`、`sample_count`。修正前為 58 passed、1 failed。
- **環境前置條件**：在全新 Qdrant（尚無 `factory_knowledge`）上首次執行為 53 passed、6 failed，其中 5 項屬
  前置條件不足，條件與準備方式見 [§4.2](#42-integration需-qdrant)。

#### 參考：測試替身輪（2026-12-06）

Embedding 改用 OpenAI-compatible **測試替身**（512 維，非語意）時為 **28 passed、15 failed、16 skipped**。
以下分類保留作為紀錄；其中 15 項品質斷言在真實 Provider 輪全部通過、16 項 skip 在快取模型後全部執行通過
（測試替身說明見 [v1.3-runtime-verification.md §2](v1.3-runtime-verification.md#2-embedding-端點說明)）：

- **28 passed**：indexing pipeline、collection 建立／清理、embedding cache、identifier keyword index、
  deploy builder／alias initialize／apply–rollback、optimizer search 的 split 隔離與 report 安全性、
  corpus pipeline 的 chunking 與 provenance 等**架構與流程**項目。
- **15 failed，全部為檢索品質斷言**：斷言「找回預期文件／E102」「optimizer 有候選通過品質 constraint
  並 lock recommendation」「LLM 依相關段落回答」。替身向量不具語意，分數低於門檻 0.55，檢索為空，
  這些斷言因而不成立。它們以 `bge-small-zh-v1.5` 與門檻 0.55 為前提，屬**模型品質相關**，
  依 v1.3.0 驗收定位不列為封版條件，但**不視為通過**。
  （`test_chunking_cache_qdrant`、`test_lifecycle`、`test_trial_runner_qdrant`、`test_rag_integration`、
  `test_retrieval_integration`、`test_identifier_aware_retrieval_qdrant` 各 1；`test_optimizer_search_qdrant` 9。）
- **16 skipped**：本機 HF cache 無 `BAAI/bge-reranker-base`（`test_rerank_qdrant.py` 9 項、
  `test_corpus_pipeline.py` 7 項；設計上**永不下載模型**，未快取即 skip）。
- 未設定 `EMBEDDING_*` 時，同一組測試有 23 項 fail／error 而非 skip（Qdrant 拒絕維度 0 的 collection）；
  判讀結果前請先確認 `EMBEDDING_*` 已設定。
- 在原生 Windows Qdrant 1.18.3 上 `test_identifiers_keyword_index_exact_match` 曾回
  `500 Gridstore error（os error 3）`；改用 Docker Qdrant 後**通過**，判定為本機原生 Qdrant 環境問題。

E2E 修正：v1.3 將前端資源與 API 呼叫改為相對路徑（`static/…`、`api/…`），E2E fixture 仍開啟
`/static/index.html`，資源被解析為 `/static/static/…` 而 404，7 項全數失敗。fixture 改由正式入口
`/` 開啟後 7 項通過（前端程式未修改）。直接開啟 `/static/index.html` 在 v1.3 起不可用；正式入口為 `/`。

### v1.3.0 Docker／Runtime 驗證

Docker image 建置、相依解耦、成功路徑、設定生效、異常處理與維度可配置性的逐項結果見
**[v1.3-runtime-verification.md](v1.3-runtime-verification.md)**。

### 誠實度說明（重要）

- Unit test **不需要任何外部服務**（Fake Embedding / Fake VectorStore / Fake LLM + 暫存 SQLite）。
- Integration／E2E 的總數是**收集到的測試數**；實際執行狀態一律以上表為準。
- **5 個 `llm_integration` 測試**在非 LLM 驗證流程中被 **deselect**（未設定 LLM 環境變數時
  自動 skip），其中包含 v1.2 的
  [`tests/integration/test_v12_agent_llm_smoke.py`](../tests/integration/test_v12_agent_llm_smoke.py)。
- **6 個 `external_api` 測試**（MOJ 全國法規資料庫契約漂移偵測）預設不執行，須顯式 `-m external_api`。

> 本專案不以「測試數字」代替實際驗證。真實 Provider 的端到端結果另見
> [v1.0-runtime-verification.md](v1.0-runtime-verification.md) 與
> [v1.2-runtime-acceptance.md](v1.2-runtime-acceptance.md)。

## 2. 測試層級與外部依賴

| 層級 | 路徑 | 外部依賴 | 說明 |
| --- | --- | --- | --- |
| Unit | `tests/unit/` | **無** | Fake Embedding / VectorStore / LLM + 暫存 SQLite 與上傳目錄 |
| Integration（非 LLM） | `tests/integration/` | **Qdrant** + OpenAI-compatible Embedding API（`EMBEDDING_*`，v1.3 起） | 真實索引／檢索／trial runner／optimizer search／deploy alias |
| Integration（LLM） | `tests/integration/test_rag_llm_smoke.py`、`test_v12_agent_llm_smoke.py` | **外部 OpenAI-compatible Provider** | 標記 `llm_integration`；未設定 `LLM_*` 時自動 skip |
| E2E | `tests/e2e/` | 已啟動的 API（Playwright + Chromium） | Retrieval Optimizer UI |

## 3. pytest markers

定義於 [`pyproject.toml`](../pyproject.toml)：

| Marker | 意義 |
| --- | --- |
| `integration` | 需要真實 Qdrant 與 Embedding API（v1.3 起為 OpenAI-compatible，見 `EMBEDDING_*`）的整合測試 |
| `llm_integration` | 需要真實 OpenAI-compatible LLM endpoint 的 smoke test（**未設定環境變數時 skip**） |

`llm_integration` 是**明確的成本與可重現性邊界**：預設驗證流程一律以 `-m "not llm_integration"`
排除它，避免在無 API key 的環境失敗，也避免對限額 Provider 產生非預期請求。

## 4. 執行方式

### 4.1 Unit（不需外部服務）

```powershell
.venv/Scripts/python.exe -m pytest tests/unit -q
```

只跑 v1.2 agent 的部分：

```powershell
.venv/Scripts/python.exe -m pytest tests/unit -q -k v12
```

### 4.2 Integration（需 Qdrant）

```powershell
.venv/Scripts/python.exe -m pytest tests/integration -q -m integration
```

> 以 `-m integration` 選取；`-m "not llm_integration"` 會一併選到 `external_api` 測試（會連線外部公開 API）。

執行前的前置條件（缺任一項時，下列測試會**失敗或 skip**，不代表程式缺陷）：

1. **Qdrant 可連線**：`docker compose up -d qdrant`（或 `docker run -p 6333:6333 qdrant/qdrant`），
   `QDRANT_URL` 指向它（預設 `http://localhost:6333`）。
2. **`EMBEDDING_*` 已設定**（`EMBEDDING_BASE_URL`／`EMBEDDING_API_KEY`／`EMBEDDING_MODEL`／
   `EMBEDDING_DIMENSION`），且端點可連線。process 環境變數優先於 `.env`。
3. **正式 collection `factory_knowledge` 已存在**：`test_baseline_evaluation`、`test_chunking_cache_qdrant`、
   `test_identifier_aware_retrieval_qdrant`（2 項）、`test_trial_runner_qdrant` 會斷言「執行後
   `factory_knowledge` 仍存在、point 數不變」，以證明測試未觸碰正式資料。在**全新 Qdrant** 上須先以
   相同 `EMBEDDING_*` 啟動 API 一次（lifespan 會依 `EMBEDDING_DIMENSION` 建立該 collection），例如
   `docker compose up -d api` 後確認 `/ready` 為 `200`；不需要上傳文件。未建立時這 5 項會失敗。
   若既有 `factory_knowledge` 的維度與 `EMBEDDING_DIMENSION` 不同，API 會拒絕啟動
   （`CollectionMismatchError`）；整合測試本身不讀寫該 collection，只比對前後狀態。
4. **Rerank 模型已快取**：`test_rerank_qdrant.py` 與 `test_corpus_pipeline.py` 的 rerank 項目需要
   `BAAI/bge-reranker-base` 已在 HF cache，且安裝 `.[rerank]`；測試設定 `HF_HUB_OFFLINE=1`，
   **永不下載**，未快取即 skip。

整合測試其餘資源使用**獨立的 `optimizer_`／`factory_test_` 前綴 collection**，
不會寫入正式的 `factory_knowledge`。

### 4.3 LLM smoke（需外部 Provider，會實際計費／計額）

```powershell
# 需先設定 LLM_BASE_URL / LLM_API_KEY / LLM_MODEL
.venv/Scripts/python.exe -m pytest tests/integration/test_rag_llm_smoke.py -m llm_integration
.venv/Scripts/python.exe -m pytest tests/integration/test_v12_agent_llm_smoke.py -m llm_integration
```

> `test_v12_agent_llm_smoke.py` **刻意寬鬆**，因此**不是** v1.2 的唯一驗收依據；
> 真正的關卡是 [v1.2-runtime-acceptance.md](v1.2-runtime-acceptance.md) 的逐項 runtime 檢查。

### 4.4 前端 E2E（Playwright）

可重現流程；`npm ci` 由 `package-lock.json` 鎖版：

```powershell
npm ci
npx playwright install chromium
npm run test:e2e
```

需要已啟動的 API；Optimizer 分頁的示範資料來源見
[developer-guide.md](developer-guide.md#6-optimizer-ui-示範資料)。

## 5. 測試設計原則

沿用 v1.0 規格（[PROJECT_SPEC.md](../PROJECT_SPEC.md) §28）與 v1.1 各 Slice 的停止條件
（[v1.1-retrieval-optimizer-plan.md](v1.1-retrieval-optimizer-plan.md)）：

- **不得讓所有 API 測試都依賴真實 Embedding 模型、真實 Qdrant 與真實 LLM。**
- Unit test 使用 Fake 元件，必須可重複執行且不需網路。
- LLM 相關測試一律可 mock；真實 Provider 只用於少量 smoke，不做大量請求。
- v1.2 另補了兩個 **deterministic（不呼叫 LLM）回歸測試**，鎖定
  「hard constraints 有被攤給 LLM」與「照抄 `editable_current_config` 並只改一個欄位可通過 Validator」
  （見 [v1.2-runtime-acceptance.md §Fix Applied](v1.2-runtime-acceptance.md#fix-applied)）。

## 6. 檢索評估（不是 pytest）

檢索品質評估是獨立的評估腳本，不在 pytest 流程內：

```powershell
# 輸出至 evaluation/runs/results.json（已 gitignore）；v1.0 當時的快照見 docs/reports/results.json
.venv/Scripts/python.exe -m evaluation.evaluate_retrieval
```

結果與方法論見 [v1.0-runtime-verification.md](v1.0-runtime-verification.md#相關檢索評估)、
[`docs/reports/baseline-v1.1.md`](reports/baseline-v1.1.md) 與
[v1.1-retrieval-optimizer-requirements.md §8](v1.1-retrieval-optimizer-requirements.md#8-metrics)。
