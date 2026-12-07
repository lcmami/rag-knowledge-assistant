# v1.3.1 乾淨環境驗收紀錄

> 日期：2026-12-07（§8、§9 與 failed 重試 / 子分頁修正為同日第二輪）。本文為**實際執行**的紀錄；未執行的項目明確標示「未執行」。
> 目的：以新使用者角度，從乾淨的程式副本依 README 操作，確認部署、錯誤處理與既有功能。
> 不包含任何模型效能比較或重新校準。

## 1. 環境

| 項目 | 值 |
| --- | --- |
| 主機 | Windows 11 Pro、Docker Desktop（Docker Engine 29.10.1）、Git Bash |
| 程式副本 | 以 `git archive` 匯出 v1.3.1 工作樹至**新目錄**（不含 `.env`、`.venv`、`storage/`、`node_modules/`） |
| Compose 專案 | 新目錄名稱 `v131-verify` → 獨立的 container 與 volume，未觸碰既有 volume |
| Python（主機） | 新建 venv，Python 3.14.10，`pip install -e ".[dev,rerank]"`（torch 2.15.0+cpu） |
| Python（image） | `python:3.12-slim`；image 774 MB（v1.3.0 為 1.3 GB） |
| Node.js | 26.14.0（CI 使用 20） |
| Qdrant | `qdrant/qdrant:v1.20.3`（compose 固定版本） |
| Embedding | 主機 Ollama `bge-m3`，1024 維，無 query instruction；容器內經 `host.docker.internal` 連線 |
| LLM | Groq `openai/gpt-oss-20b` |
| Rerank 模型 | `BAAI/bge-reranker-base`（主機 HF cache 既有，測試以 `HF_HUB_OFFLINE=1` 執行，未下載） |

## 2. 部署流程（README Quick Start）

| # | 操作 | 結果 |
| --- | --- | --- |
| 1 | 未建立 `.env` 執行 `bash deploy.sh` | 由 `.env.example` 產生 `.env`，提示填寫 Embedding 後**以 exit 1 結束**，未 build |
| 2 | `.env` 未填 Embedding 再執行 `bash deploy.sh` | 列出缺少的三個 `EMBEDDING_*`，exit 1 |
| 3 | 直接使用 `.env.example` 內容 `docker compose up -d --build` | API 啟動；`/health` 200；`/ready` 503：`qdrant: ok, collection: unknown, embedding: not_configured, metadata_db: ok, llm_config: error`；上傳回 `500 EMBEDDING_ERROR`（訊息指出未設定）；`GET /` 200 |
| 4 | 填入 `EMBEDDING_BASE_URL=http://host.docker.internal:11434/v1`、`EMBEDDING_API_KEY=ollama`、`EMBEDDING_DIMENSION=1024` 與 LLM 設定後 `bash deploy.sh` | 7 個步驟全數通過：`/ready` 200（五項皆 ok/loaded）、`/api/retrieve` smoke 200，顯示「部署完成」，exit 0 |

`deploy.sh` 的其他失敗路徑（localhost URL、維度格式、build 失敗、`/health` 逾時、容器結束、
`/ready` 失敗、Embedding 端點不可用）由 `tests/unit/test_deploy_script.py` 以 stub docker / curl 驗證。

## 3. RAG 功能（真實 Provider）

| 操作 | 結果 |
| --- | --- |
| 上傳 `sample_docs/` 5 份文件（md / txt / pdf） | 4 份 `201 indexed`（chunk 數 5 / 5 / 1 / 4）；1 份 `409`，原因見 §6.1 |
| 刪除該筆 `failed` 文件後重新上傳 | `204` → `201 indexed`（5 chunks）（第一輪，修正前的做法；修正後見 §8） |
| 重複上傳同一檔案 | `409 DUPLICATE_DOCUMENT` |
| `/api/retrieve`「設備出現 E102 警報代表什麼？」 | 4 筆，S1 = `equipment_alarm_manual.md`「E102 感測器通訊異常」（score 0.7225） |
| `/api/query` 同上（含處理方式） | `200`，回答 E102 為感測器通訊異常並列出處理步驟，引用 `[S1]`、`[S2]`，sources 皆為後端檢索結果 |
| `/api/query`「MES 系統的工單狀態有哪些？」 | `200`，回答五種狀態並引用 `mes_operation_sop.md` |
| `/api/query`「今天台北天氣如何？」 | `200` 第一層拒答（threshold），`generation_time_ms: 0`，未呼叫 LLM |
| `/api/query`「CX-500 機台的保固期是幾年？」 | `200` 拒答（檢索有結果、LLM 判定文件無答案），`sources: []` |
| 問題 480 字元 / 481 字元（instruction 為空） | `200` / `422`：「question 長度不可超過 480 字元（EMBEDDING_MAX_TOKENS=480，含 query instruction 0 字元）。」；`/api/query` 亦為 `422` |
| `top_k: 11` | `422`「top_k 不可超過 10。」 |
| 前端 `/`、`static/*.js`、`static/styles.css`、`/docs` | 皆 `200` |
| Optimizer 唯讀 API（以 `optimizer-cli` 產生的 demo DB） | `/api/optimizer/overview` `available: true`、`is_demo_fixture: true` |

## 4. 測試（乾淨副本）

| 層級 | 指令 | 結果 |
| --- | --- | --- |
| Unit | `pytest tests/unit` | **1300 passed**（含 `[rerank]`，因此 6 個 torch 測試也執行） |
| Unit（PR1 單獨） | 只含程式修正的樹，新 venv、`.[dev]`（無 torch） | **1294 passed, 6 skipped**（skip 皆為需要 torch 的 reranker 契約測試） |
| Integration | `pytest tests/integration -m integration`（Qdrant + Ollama `bge-m3`） | **59 passed, 0 skipped, 0 failed**（11 deselected = 5 LLM + 6 external_api） |
| LLM smoke | `pytest tests/integration -m llm_integration`（Groq `openai/gpt-oss-20b`） | **5 passed** |
| External API | `-m external_api` | **未執行**（會下載法務部公開資料；本版未修改 corpus client） |
| 前置條件 gate | Qdrant 指向不存在的位址 | 預設執行：64 skipped、結尾一行說明原因；`-m integration`：第一項即 error（以 `-x` 停止） |
| 收集 | `pytest tests --co`（未加 `-m`） | 1364/1370 collected，6 個 `external_api` deselected |
| E2E | `npm ci` → `npx playwright install chromium` → `npm run test:e2e` | **7 passed** |

## 5. 文件指令與 CI 設定

| 項目 | 結果 |
| --- | --- |
| CI `docker` job 本機重現（新副本、`cp .env.example .env`） | `bash -n deploy.sh` ok；`docker compose config -q` ok；`docker build` ok；容器 `/health` 200、`/ready` 503 且 `embedding: not_configured` → 通過 |
| `docker compose --profile cli run --rm optimizer-cli python -m scripts.seed_optimizer_ui_demo ...` | exit 0 |
| `docker compose --profile cli run --rm optimizer-cli python -m evaluation.v11.cli run --config evaluation/configs/slice2-smoke.json --db ...` | exit 0，`status=completed`（容器內經 `env_file` 取得 Embedding 設定；v1.3.0 的 `optimizer-cli` 沒有 `env_file`） |
| `python -m evaluation.evaluate_retrieval` | exit 0（輸出 threshold 表後刪除 `factory_evaluation`） |
| `python -m evaluation.v11.search.cli search --config evaluation/configs/slice5-optimizer-smoke-v2.json --db ...` | exit 0 |
| `python -m evaluation.v12.agent.cli optimize --config evaluation/configs/v12-agent-smoke.json --planner fake --max-rounds 2` → `show` | exit 0；`Residual Collections: []` |
| `python -m evaluation.v11.review.cli --help` | exit 0 |
| 本機 venv：`.env.example` + localhost Embedding，`uvicorn app.main:app` | 啟動；`/ready` 除 `llm_config` 外皆 ok；上傳 `201`；相對路徑 `storage/...` 建立於專案目錄 |
| Markdown 連結（README、CHANGELOG、THIRD_PARTY_NOTICES、docs/**、資料 README） | 檔案與 anchor 皆可解析，0 broken |
| `.github/workflows/ci.yml` | YAML 可解析；`docker` job 已於本機重現。**unit（3.11 / 3.12 / 3.13）與 e2e job 尚未在 GitHub 上實際執行**（本機只有 Python 3.14） |

上表各指令的 Embedding 設定於主機端以環境變數提供（`EMBEDDING_BASE_URL=http://localhost:11434/v1` 等）。
數值輸出（threshold 表、metric）屬 `bge-m3` 下的執行結果，**未**與歷史報告比較。

## 6. 驗收中發現的問題

### 6.1 `failed` 文件阻擋重新上傳（**第二輪已修正**）

在 Embedding 未設定時上傳的文件被記錄為 `failed`；補上設定後上傳同一檔案回 `409 DUPLICATE_DOCUMENT`。
這是 v1.0 起「保留失敗紀錄」的設計（[v1.0 規格](../v1.0/project-spec.md) §14.1），並非 v1.3.1 引入。

第二輪修正：`failed` 記錄以條件式 `UPDATE ... WHERE status='failed'` 原子地改回 `indexing`，沿用原 `document_id`；
重新索引前先刪除該 `document_id` 的殘留 Qdrant points（chunk id 為隨機 UUID，必須依 `document_id` 刪除）與上傳目錄。
`indexing` / `indexed` 的重複上傳仍回 `409`；兩個並行重試只有一個能取得，另一個回 `409`。
單元測試：`tests/unit/test_indexing_service.py`（重試成功、殘留清除、重試再失敗、非 failed 仍拒絕、並行取得）、
`tests/unit/test_document_api.py`（API 層 failed → 201 → 409）。實機驗證見 §8。

### 6.4 Optimizer 作用中子分頁顯示為空白藍色方塊（**第二輪已修正**）

原因：全域 `button:hover`（specificity 0,1,1）的藍底蓋過 `.subtab` 的 `background: none`（0,1,0），
而 `.subtab:hover` 又把文字設為同色系深藍；點選後滑鼠仍停在作用中子分頁上，因此呈現空白藍色方塊。
截圖腳本以 Playwright 點選後直接擷取，所以 v1.1 起的截圖都有此現象。

修正：`.tab:hover`、`.subtab:hover` 明確設 `background: none`（只改這兩條規則，無其他 UI 變更）。
新增 E2E `16.8`：逐一點選並 hover 四個子分頁與上層 Optimizer 分頁，斷言背景透明；此測試在修正前失敗、修正後通過。
`docs/screenshots/v1.1/` 四張截圖以 `node scripts/capture_optimizer_screenshots.mjs` 重新產生（既有 demo fixture，未重建）。

### 6.2 Windows `curl.exe` 傳送中文 JSON 失敗（環境限制）

Git Bash 中 `curl -d '{"question":"E102 警報…"}'` 送出的是系統碼頁（cp950）位元組，API 回 `400`。
以 `--trace-ascii` 確認兩個中文字被送成 4 bytes。改由 stdin 傳送（`printf ... | curl --data-binary @-`）即正常。
README 已加註替代做法；`deploy.sh` 的 smoke request 為 ASCII，不受影響。

### 6.3 本機 `.env` 的 LLM 模型已下架

驗收副本最初沿用開發機 `.env` 的 `LLM_MODEL=llama-3.3-70b-versatile`，Provider 回 404（`LLM_SERVICE_ERROR` 502）；
`GET /models` 確認該模型已不在清單中。驗收副本改用 v1.3.0 驗證過的 `openai/gpt-oss-20b` 後通過。
開發機自己的 `.env` 未修改。

### 6.5 GitHub Actions 首次執行發現的平台相依錯誤（**已修正**）

PR1 首次在 GitHub Actions（Ubuntu）執行時，unit job 在 3.11 / 3.12 / 3.13 皆為 `3 failed, 1298 passed, 6 skipped`：
`stable_model_identifier` 以 `os.path` / `os.sep` 判斷路徑，在 Linux 上把 `BAAI/bge-small-zh-v1.5` 截成
`bge-small-zh-v1.5`，且不會去除 `C:\Users\...` 這類 Windows 路徑。本機只在 Windows 執行，因此先前未發現。
改為與平台無關的判斷後，於 Windows venv 與 Linux 容器（`python:3.12-slim`）皆通過，並以追加 commit 推送到 PR1。

## 7. 未涵蓋

- Linux Docker Engine 主機（`host-gateway`、Ollama `OLLAMA_HOST`）只依文件與 compose 設定確認，**未實機執行**。
- `external_api` 測試未執行。
- 自 v1.3.0 升級只在 Windows Docker Desktop 上以 sample_docs 驗證（§8）；未以大型或真實 production 資料驗證。
- Qdrant 自高於 v1.20.3 的 `latest` 降版的情境未驗證（本機 `latest` 與 `v1.20.3` 為同一 image）。

## 8. 自 v1.3.0 升級驗證

> 目的：確認沿用 v1.3.0 建立的資料升級到 v1.3.1 後，既有文件、向量、查詢與新上傳皆正常。
> **未使用、未修改**開發機原有的 volume、`storage/` 或 `.env`。

### 8.1 環境

| 項目 | 值 |
| --- | --- |
| 程式 | v1.3.0：`git archive v1.3.0`；v1.3.1：PR1 第一個 commit 加上 PR2 內容的樹，各匯出至暫存目錄。之後追加的 `f30a14f`（§6.5）只修改離線評估層，`app/`、Dockerfile、compose、`pyproject.toml`、`deploy.sh` 與驗證時相同 |
| Compose 專案 | `-p v131-upgrade`：獨立 container、network 與 volume（`v131-upgrade_app_storage`、`v131-upgrade_qdrant_data`） |
| Port | 暫存副本的 compose 改為 18000 / 16333 / 16334，避免與既有部署衝突 |
| `.env` | 暫存副本內新建，依 v1.3.0 `.env.example` 填入 Ollama `bge-m3`（1024 維、無 instruction）；LLM 為本機 Ollama `qwen3.5:4b` |
| Qdrant | v1.3.0 compose 為 `latest`，v1.3.1 為 `v1.20.3`；本機兩個 tag 為同一 image，因此**沒有**版本變動 |

### 8.2 步驟與結果

| # | 操作 | 結果 |
| --- | --- | --- |
| 1 | 以 v1.3.0 `docker compose up -d --build` | `/ready` 200（五項 ok/loaded） |
| 2 | 上傳 `equipment_alarm_manual.md`、`mes_operation_sop.md`、`equipment_maintenance_manual.pdf` | 皆 `201 indexed`（5 / 4 / 5 chunks） |
| 3 | 停止 Qdrant 後上傳 `manufacturing_data_dictionary.txt`，再啟動 Qdrant 重新上傳 | 第一次 `503 VECTOR_STORE_ERROR` → 記錄為 `failed`；第二次 **`409`**（重現 §6.1 缺陷） |
| 4 | 記錄升級前狀態 | 4 筆文件（3 indexed、1 failed）；Qdrant 14 points（5 / 5 / 4），1024 維 Cosine；`/api/retrieve`「E102 警報代表什麼？應如何處理？」前 3 筆 score 0.7216 / 0.6108 / 0.5506；`/api/query` 回答 E102 為感測器通訊異常並引用 `[S1]`、`[S2]` |
| 5 | `docker compose -p v131-upgrade down`（不加 `-v`）→ 以 v1.3.1 `up -d --build` | 沿用同一組 volume；`/health` 200、`/ready` 200；image 774 MB |
| 6 | 比對文件清單 | 4 筆的 `document_id`、檔名、狀態、chunk 數、大小、`created_at` **完全相同** |
| 7 | 比對 Qdrant | 14 points，各文件數量與升級前相同 |
| 8 | 相同問題 `/api/retrieve` | 前 3 筆檔名、內容、score **與升級前完全相同** |
| 9 | 相同問題 `/api/query` | `200`，回答內容與引用來源與升級前一致 |
| 10 | 重新上傳步驟 3 的 `failed` 文件 | **`201 indexed`**，沿用原 `document_id`（1 chunk）；上傳目錄只有一個檔案 |
| 11 | 再次上傳同一檔案 | `409`（`details.document_id` 為同一筆） |
| 12 | 上傳新文件 `api_integration_spec.md` | `201 indexed`（5 chunks）；`/api/retrieve`「API Token 的有效時間是多久？」S1 為該文件（0.7969）；`/api/query` 回答 3600 秒並引用 `[S1]` |
| 13 | 重複上傳升級前已 indexed 的文件 | `409` |
| 14 | 500 字元問題 `/api/retrieve` | `422` |
| 15 | 最終狀態 | 5 筆文件全部 `indexed`；Qdrant 20 points（5 / 5 / 4 / 1 / 5），**每份文件 points 數 = chunk_count，無重複向量**；API log 無 error / traceback |
| 16 | 前端 `/`、`static/app.js`、`static/styles.css`、`static/optimizer.js` | 皆 `200`；`styles.css` 含修正後的 hover 規則 |

`/api/query` 第一次以 `LLM_MAX_TOKENS=400` 執行時回 `LLM_EMPTY_RESPONSE`：`qwen3.5:4b` 為 reasoning 模型，
token 預算在思考階段用完。這是驗收環境的 LLM 設定問題，與升級無關；調為 4000 後 v1.3.0、v1.3.1 皆正常，表中為調整後的結果。

## 9. 第二輪測試（failed 重試與子分頁修正後）

| 層級 | 環境 | 結果 |
| --- | --- | --- |
| Unit | 開發 venv（Python 3.14，含 `[rerank]`），完整工作樹與單獨 PR1 樹各執行一次 | **1307 passed**（新增 7 項） |
| Integration（`-m integration`） | §8 的獨立 Qdrant（port 16333，collection `v131_it_knowledge`）+ Ollama `bge-m3` | **59 passed, 0 skipped, 0 failed**（11 deselected） |
| E2E | Playwright Chromium，API mock | **8 passed**（新增 `16.8`；修正前 `16.8` 失敗） |
| GitHub Actions | PR #11，run `47849739578`（commit `f30a14f`，Ubuntu） | unit 3.11 / 3.12 / 3.13 各 **1301 passed, 6 skipped**（6 個 `requires_torch`）；E2E **8 passed**；Docker build & deploy config **pass**。首次執行的失敗見 §6.5 |
