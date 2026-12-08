# Testing

> 測試範圍、執行方式、前置條件，以及**哪些數字是實際跑出來的、哪些只是收集到的測試數**。
> 語言：繁體中文。

## 1. 測試規模與實跑結果

```text
1307 unit tests              # 不需外部服務、不連網
70   integration          # 59 integration（非 LLM）+ 5 llm_integration + 6 external_api（收集數）
8    Playwright E2E       # API 以 mock 隔離；需 Node.js + Chromium
```

### v1.3.1 乾淨環境驗收

2026-12-07，以 `git archive` 匯出的乾淨副本、新建 venv（Python 3.14）執行：

| 層級 | 環境 | 結果 |
| --- | --- | --- |
| Unit | `.[dev,rerank]`（含 torch） | **1300 passed** |
| Unit | `.[dev]`（無 torch，等同 Docker image 相依） | **1294 passed, 6 skipped**（6 個 `requires_torch`） |
| Integration（`-m integration`） | Docker Qdrant v1.20.3 + Ollama `bge-m3`（1024 維）+ 已快取 `bge-reranker-base` | **59 passed, 0 skipped, 0 failed** |
| LLM smoke（`-m llm_integration`） | 同上 + Groq `openai/gpt-oss-20b` | **5 passed** |
| External API（`-m external_api`） | — | **未執行**（本版未修改 corpus client） |
| E2E | Node.js 26 + Playwright Chromium，API mock | **7 passed** |
| CI `docker` job | 本機重現 | **通過**；GitHub Actions 實際結果見下方第二輪說明 |

第二輪（`failed` 文件重試與子分頁樣式修正後）：unit **1307 passed**（新增 7 項）、E2E **8 passed**（新增 1 項）、
integration **59 passed**（獨立環境重跑）；GitHub Actions（Ubuntu）unit 3.11 / 3.12 / 3.13 各 **1301 passed, 6 skipped**、E2E 8 passed、Docker job pass，見 [acceptance-v1.3.1.md §9](history/v1.3/acceptance-v1.3.1.md#9-第二輪測試failed-重試與子分頁修正後)。

逐項過程見 [acceptance-v1.3.1.md](history/v1.3/acceptance-v1.3.1.md)。

### 誠實度說明

- Unit test **不需要任何外部服務**（Fake Embedding / Fake VectorStore / Fake LLM + 暫存 SQLite），也不連網。
- Integration／E2E 的總數是**收集到的測試數**；實際執行狀態一律以上表為準。
- 前置條件不足時，預設執行會 **skip** 並在結尾列出原因；以 `-m integration`／`-m llm_integration`
  明確要求時改為**失敗**（§3）。因此驗收一律用明確的 `-m`，「全數 skip」不會被當成通過。

## 2. 測試層級與外部依賴

| 層級 | 路徑 | 外部依賴 | CI |
| --- | --- | --- | --- |
| Unit | `tests/unit/` | **無** | ✅ Python 3.11 / 3.12 / 3.13 |
| Integration | `tests/integration/`（marker `integration`） | Qdrant + OpenAI-compatible Embedding API；rerank 項目另需已快取的 `BAAI/bge-reranker-base` | ✗（需本機服務） |
| LLM smoke | `test_rag_llm_smoke.py`、`test_v12_agent_llm_smoke.py`（marker `llm_integration`） | 上述 + 外部 LLM Provider（會計費 / 計額） | ✗ |
| External API | `test_corpus_external_api.py`（marker `external_api`） | 法務部全國法規資料庫公開 API | ✗ |
| E2E | `tests/e2e/`（Playwright） | 無：自動啟動 `uvicorn`（`SKIP_STARTUP_SERVICES=1`），API 以 `page.route` mock | ✅ |
| Docker | `.github/workflows/ci.yml` 的 `docker` job | 無 | ✅ build + 啟動 smoke |

## 3. pytest markers 與前置條件

定義於 [`pyproject.toml`](../pyproject.toml)，規則實作於 [`tests/conftest.py`](../tests/conftest.py) 與
[`tests/prerequisites.py`](../tests/prerequisites.py)：

| Marker | 前置條件 | 未滿足時（預設執行） | 未滿足時（以 `-m` 明確要求） |
| --- | --- | --- | --- |
| `integration` | Qdrant 可連線（`GET {QDRANT_URL}/collections`）＋ `EMBEDDING_BASE_URL`／`API_KEY`／`DIMENSION` 已設定 | skip，結尾列出原因 | **失敗**（error） |
| `llm_integration` | 上述 ＋ `LLM_BASE_URL`／`LLM_API_KEY`／`LLM_MODEL` **環境變數** | skip | **失敗** |
| `external_api` | 網路 | **不收集**（deselect） | 執行 |

- Embedding 設定讀取環境變數與專案根目錄的 `.env`（與 `Settings()` 相同，環境變數優先）；
  LLM 設定只讀環境變數，避免 `.env` 中的金鑰讓一般測試意外呼叫付費 Provider。
- `external_api` 只有在 `-m` 運算式中**正向**出現時才收集；`-m "not llm_integration"` 等運算式不會帶入它。
- `requires_torch` 不是 marker，而是 `skipif`：未安裝 `.[rerank]`（torch）時，6 個 reranker 契約單元測試會 skip。
- 前置條件只檢查設定與 Qdrant 是否可連線，**不會**預先呼叫 Embedding / LLM API；端點錯誤會在測試中直接失敗。

## 4. 執行方式

指令以 Linux / macOS / Git Bash 表示；Windows PowerShell 將 `.venv/bin/python` 換成 `.venv\Scripts\python.exe`。

### 4.1 Unit（不需外部服務）

```bash
python -m pytest tests/unit -q
python -m pytest tests/unit -q -k v12      # 只跑 v1.2 agent / optimizer
```

### 4.2 Integration

```bash
# 前置：Qdrant（與 compose 相同版本）與 Embedding API
docker run -d --name qdrant-test -p 6333:6333 qdrant/qdrant:v1.20.3
export EMBEDDING_BASE_URL=http://localhost:11434/v1 EMBEDDING_API_KEY=ollama \
       EMBEDDING_DIMENSION=1024 EMBEDDING_MODEL=bge-m3 EMBEDDING_QUERY_INSTRUCTION=

python -m pytest tests/integration -m integration -q
```

除 §3 的自動檢查外，還有兩項**測試本身會驗證**的條件（缺少時會失敗，不是程式缺陷）：

1. **正式 collection `factory_knowledge` 已存在**：`test_baseline_evaluation`、`test_chunking_cache_qdrant`、
   `test_identifier_aware_retrieval_qdrant`（2 項）、`test_trial_runner_qdrant` 會斷言「執行後
   `factory_knowledge` 仍存在、point 數不變」，以證明測試未觸碰正式資料。在**全新 Qdrant** 上須先以
   相同 `EMBEDDING_*` 啟動 API 一次（lifespan 會依 `EMBEDDING_DIMENSION` 建立該 collection），
   確認 `/ready` 的 `collection` 為 `ok`；不需要上傳文件。既有 `factory_knowledge` 維度不同時 API 會拒絕啟動。
2. **Rerank 模型已快取**：`test_rerank_qdrant.py` 與 `test_corpus_pipeline.py` 的 rerank 項目需要
   `BAAI/bge-reranker-base` 已在 HF cache，且安裝 `.[rerank]`；測試設定 `HF_HUB_OFFLINE=1`，
   **永不下載**，未快取即 skip（這是唯一刻意保留的 skip，因為下載大型模型不屬於測試的職責）。

品質相關斷言（找回 E102、門檻 0.55 等）以 `bge-small-zh-v1.5` 或 `bge-m3` 為前提；改用其他模型時可能失敗。
整合測試其餘資源使用**獨立的 `optimizer_`／`factory_test_` 前綴 collection**，不會寫入 `factory_knowledge`。

### 4.3 LLM smoke（需外部 Provider，會實際計費／計額）

```bash
export LLM_BASE_URL=... LLM_API_KEY=... LLM_MODEL=...     # 只放在本機 shell，不要寫入檔案或 log
python -m pytest tests/integration -m llm_integration -q
```

> `test_v12_agent_llm_smoke.py` **刻意寬鬆**，因此**不是** v1.2 的唯一驗收依據；
> 真正的關卡是 [v1.2 runtime acceptance](history/v1.2/runtime-acceptance.md) 的逐項 runtime 檢查。

### 4.4 External API（會連線公開網站）

```bash
python -m pytest tests/integration -m external_api -q
```

### 4.5 前端 E2E（Playwright）

```bash
npm ci
npx playwright install chromium
npm run test:e2e
```

Playwright 會自動以 `SKIP_STARTUP_SERVICES=1` 啟動 `uvicorn`（預設使用 `.venv` 的 Python；
可用 `OPT_E2E_PYTHON` 指定，例如 CI 設為 `python`），所有 API 皆以 `page.route` mock，
**不需要**事先啟動 API、Qdrant 或任何 Provider。

### 4.6 CI

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) 在 push 到 `main` 與每個 PR 執行：

| Job | 內容 |
| --- | --- |
| `unit` | Python 3.11 / 3.12 / 3.13，`pip install -e ".[dev]"`（不含 torch），`pytest tests/unit` |
| `e2e` | Python 3.12 + Node 20，`npm ci`、Playwright Chromium、`npm run test:e2e` |
| `docker` | `bash -n deploy.sh`、以 `.env.example` 驗證 `docker compose config`、`docker build`，並啟動 image 確認 `/health` 200、`/ready` 503（`embedding: not_configured`） |

CI 不下載 Embedding / rerank 模型、不使用任何 API key；integration、LLM smoke 與 external API 不在 CI 執行。

## 5. 歷史：v1.3.0 封版檢查實跑結果

> 以下為 v1.3.0 當時的紀錄，數字與當時的測試規則不變；指令與前置條件以本文 §3、§4 為準。

### 實跑結果

| 層級 | 環境 | 結果 |
| --- | --- | --- |
| Unit | 開發 venv（含 `[rerank]`：torch / sentence-transformers） | **1222 passed**（2026-12-07 重跑） |
| Unit | 乾淨 venv，只裝 `.[dev]`（無 torch，模擬 Docker image 相依） | **1216 passed, 6 skipped**（6 個需 torch 的 reranker 契約測試，標記 `requires_torch`） |
| Integration（59 non-LLM） | Docker Qdrant 1.20.3 + **真實 Embedding Provider**（Ollama `bge-m3`，1024 維）+ 已快取 `bge-reranker-base` | **59 passed、0 failed、0 skipped**（2026-12-07，修正過時測試後重跑） |
| Integration（5 llm_integration） | 同上 + Groq `openai/gpt-oss-20b` | **5 passed**（2026-12-07） |
| Integration（6 external_api） | — | **未執行**（本次封版未改動 external corpus client） |
| E2E（7） | Node.js 26 + Playwright Chromium，API 以 mock 隔離 | **7 passed**（2026-12-06） |

真實 Provider 輪的過程與分類（逐項見 [v1.3.0 runtime verification §11](history/v1.3/runtime-verification-v1.3.0.md#11-整合測試真實-provider)）：

- **過時測試（已修正）**：`test_v2_all_four_constraints_actually_computed_on_validation` 仍斷言 4 項 constraint，
  但 v1.3 已從 `slice5-optimizer-smoke-v2.json` 刻意移除 p95 latency constraint。已改為
  `test_v2_all_three_constraints_actually_computed_on_validation`，**明確比對三項 constraint 名稱**，並逐項確認
  `computable`、`observed_value`、`sample_count`。修正前為 58 passed、1 failed。
- **環境前置條件**：在全新 Qdrant（尚無 `factory_knowledge`）上首次執行為 53 passed、6 failed，其中 5 項屬
  前置條件不足，條件與準備方式見 [§4.2](#42-integration)。

#### 參考：測試替身輪（2026-12-06）

Embedding 改用 OpenAI-compatible **測試替身**（512 維，非語意）時為 **28 passed、15 failed、16 skipped**。
以下分類保留作為紀錄；其中 15 項品質斷言在真實 Provider 輪全部通過、16 項 skip 在快取模型後全部執行通過
（測試替身說明見 [v1.3.0 runtime verification §2](history/v1.3/runtime-verification-v1.3.0.md#2-embedding-端點說明)）：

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
**[v1.3.0 runtime verification](history/v1.3/runtime-verification-v1.3.0.md)**。

#### v1.3.0 當時的說明

- Unit test **不需要任何外部服務**（Fake Embedding / Fake VectorStore / Fake LLM + 暫存 SQLite）。
- Integration／E2E 的總數是**收集到的測試數**；實際執行狀態一律以上表為準。
- 上述前置條件、skip 與 `external_api` 行為描述的是 **v1.3.0**；v1.3.1 起的規則見 §3、§4。

> 本專案不以「測試數字」代替實際驗證。真實 Provider 的端到端結果另見
> [v1.0-runtime-verification.md](history/v1.0/runtime-verification.md) 與
> [v1.2-runtime-acceptance.md](history/v1.2/runtime-acceptance.md)。

## 6. 測試設計原則

沿用 [v1.0 專案規格](history/v1.0/project-spec.md) §28與 v1.1 各 Slice 的停止條件
（[v1.1-retrieval-optimizer-plan.md](history/v1.1/retrieval-optimizer-plan.md)）：

- **不得讓所有 API 測試都依賴真實 Embedding 模型、真實 Qdrant 與真實 LLM。**
- Unit test 使用 Fake 元件，必須可重複執行且不需網路。
- LLM 相關測試一律可 mock；真實 Provider 只用於少量 smoke，不做大量請求。
- v1.2 另補了兩個 **deterministic（不呼叫 LLM）回歸測試**，鎖定
  「hard constraints 有被攤給 LLM」與「照抄 `editable_current_config` 並只改一個欄位可通過 Validator」
  （見 [v1.2 runtime acceptance §Fix Applied](history/v1.2/runtime-acceptance.md#fix-applied)）。

## 7. 檢索評估（不是 pytest）

檢索品質評估是獨立的評估腳本，不在 pytest 流程內：

```bash
# 需 Qdrant 與 EMBEDDING_*。輸出至 evaluation/runs/results.json（已 gitignore）；v1.0 當時的快照見 docs/reports/v1.0/retrieval-eval-v1.0.json
python -m evaluation.evaluate_retrieval
```

結果與方法論見 [v1.0-runtime-verification.md](history/v1.0/runtime-verification.md#相關檢索評估)、
[`docs/reports/v1.1/baseline-v1.1.md`](reports/v1.1/baseline-v1.1.md) 與
[v1.1-retrieval-optimizer-requirements.md §8](design/v1.1-retrieval-optimizer-requirements.md#8-metrics)。
