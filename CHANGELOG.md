# Changelog

格式參考 [Keep a Changelog](https://keepachangelog.com/zh-TW/1.1.0/)。日期為 tag 建立日期。
v1.3.0 以前的條目由 git 歷史與當時文件整理而成。

## [1.3.1] — 2026-12-08

修正 v1.3.0 的部署與執行期缺陷，並整理文件結構。**沒有新增產品功能**，也沒有重新量測或重新校準任何模型。

### 修正

- **`failed` 文件可直接重新上傳**：v1.3.0 中索引失敗的文件仍參與 SHA-256 重複檢查，修正原因後重新上傳
  同一檔案會回 `409`，必須先刪除。現在 `failed` 記錄會以原子操作改回 `indexing`，沿用原 `document_id`
  重新索引；重試前先刪除殘留的 Qdrant points 與上傳檔案，不會產生重複的 chunk、向量或 SQLite 記錄。
  `indexing` / `indexed` 的重複上傳仍回 `409`。
- **Optimizer 子分頁顯示為空白藍色方塊**：全域 `button:hover` 的藍底會蓋過分頁按鈕的透明背景，
  點選後滑鼠停留的作用中子分頁文字與背景同色。分頁按鈕現在不套用該藍底；Optimizer 截圖已重新產生。
- **模型 identifier 去路徑在 Linux 上錯誤**：評估層 fingerprint 的 `stable_model_identifier` 依賴 `os.path` / `os.sep`，
  在 Linux（CI、Docker image）會把 `BAAI/bge-small-zh-v1.5` 這類 repo id 截成最後一段，Windows 路徑也不會被去除。
  現在判斷與平台無關。此問題由首次在 GitHub Actions（Linux）執行單元測試時發現。
- **`.env.example` 可直接使用**：v1.3.0 複製 `.env.example` 後，空白的 `EMBEDDING_DIMENSION=` 會讓
  Settings 驗證失敗、API 無法啟動。現在空白維度視為未設定（`/ready` 回 `embedding: not_configured`）；
  非數字仍會被拒絕。範例的路徑改為相對路徑，並移除未被程式讀取的 `HOST`、`PORT`、`MAX_UPLOAD_SIZE_MB`。
- **`deploy.sh` 不再在失敗時顯示成功**：新增相依工具、Docker daemon、`.env` 必填欄位、維度格式、
  容器內不可用的 `localhost` Embedding URL 等檢查；build 失敗即停止；等待 `/health`、檢查 `/ready`，
  並以一次 `/api/retrieve` 確認 Embedding 端點可連線。任何一步失敗都以非 0 結束並顯示 log。
- **問題長度限制回應錯誤**：超過 `EMBEDDING_MAX_TOKENS − len(EMBEDDING_QUERY_INSTRUCTION)` 字元的問題，
  `/api/retrieve` 與 `/api/query` 由 `500 EMBEDDING_ERROR` 改為 `422`，並說明實際上限。
- **Embedding fingerprint 的 provider 與 cache 隔離**：v1.3.0 的 fingerprint 仍記錄
  `provider: sentence_transformers`，且不區分 Embedding 端點，不同服務的同名模型可能共用 cache。
  現在 provider 為 `openai_compatible`，並納入正規化後的 endpoint（不含 API key、帳密、query string）。
- **Docker**：移除已不使用的 `hf_cache` volume 與 `HF_HOME`；移除 `build-essential`
  （image 由約 1.3 GB 降為約 0.8 GB）；`.dockerignore` 排除 docs、測試產物、本機資料與評估暫存；
  `optimizer-cli` 補上 `env_file`（原本讀不到 `EMBEDDING_*`）。
- **Qdrant 版本固定**為 v1.3.0 驗收實測的 `qdrant/qdrant:v1.20.3`（原為 `latest`）。
- **Linux / Windows**：`api`、`optimizer-cli` 加入 `host.docker.internal:host-gateway`，Linux Docker Engine
  也能連到主機上的 Embedding 服務；新增 `.gitattributes` 讓 shell script 與 Docker 設定以 LF 簽出。
- **Optimizer 截圖腳本**：改從正式入口 `/` 開啟（原本開 `/static/index.html` 會 404），自動建立輸出目錄。
- **整合測試前置條件**：缺少 Qdrant / Embedding / LLM 時，預設執行只 skip 一次並在結尾列出原因；
  以 `-m integration` 或 `-m llm_integration` 明確要求時改為**失敗**，避免驗收時被整批 skip 掩蓋。
- **外部 API 測試改為明確 opt-in**：`external_api` 測試預設不收集，只有 `-m external_api` 才執行；預設測試不連網。
- **Grid Optimizer 測試**：原本是需手動執行的腳本，改為 pytest 收集的單元測試（以 fake embedding 實際跑 runner）。

### 相容性影響

- 新 fingerprint 與 v1.3.0 不同：v1.3.0 以前的離線評估 embedding cache 不會再被命中（檔案保留、不刪除），
  事先記錄的 `expected_embedding_fingerprint_hash` 需重新取得。Qdrant 正式向量不受影響，不需重新 indexing。
- 舊的 `hf_cache` volume 不會被刪除，可自行移除。
- `failed` 文件重新上傳由 `409` 改為 `201`（沿用原 `document_id`）；依賴舊行為的用戶端需調整。
- 若先前以 `qdrant:latest` 執行且版本高於 v1.20.3，升級前請調整 compose 的 image 版本。
  詳見 [docs/deployment.md](docs/deployment.md#6-自-v130-升級)。

### 新增

- GitHub Actions CI：Python 3.11–3.13 單元測試、Playwright E2E（mock API）、Docker build 與啟動 smoke test。
  不下載模型、不使用 API key。
- 測試：`failed` 文件重試（含並行取得與殘留清除）、作用中子分頁 hover 樣式（E2E）、`.env.example`、問題長度、fingerprint、`deploy.sh`（以 stub docker / curl 測試失敗路徑）、
  測試前置條件、前端入口。

### 文件

- README 改寫為新使用者導向（英文摘要、結果、截圖、Quick Start 前移）。
- 新增 [docs/README.md](docs/README.md)（文件索引）、[docs/deployment.md](docs/deployment.md)、
  [docs/known-limitations.md](docs/known-limitations.md)、[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)、
  SciFact 與 MOJ 資料的授權說明（SciFact 記錄實際來源、上游授權變更與各發布管道標示差異）。
- `docs/` 分為 current / design / plans / history / reports；`PROJECT_SPEC.md` 移至
  `docs/history/v1.0/project-spec.md` 並移除與產品無關的個人內容。
- 歷史文件加上狀態說明；歷史數字不變，無法確認的實驗條件標示為未知。
- 過時的一次性腳本移至 `scripts/archive/`；移除未被引用的自動錄影檔。

## [1.3.0] — 2026-12-07

- API 可在 Embedding 未完整設定時啟動，`/ready` 回 `embedding: not_configured`（503）。
- `sentence-transformers` / `transformers` 改為選用 extra `[rerank]`，production image 不含 torch。
- E2E 改由正式入口 `/` 開啟。
- 以 Ollama `bge-m3` 與 Groq `openai/gpt-oss-20b` 完成執行期驗收
  （[紀錄](docs/history/v1.3/runtime-verification-v1.3.0.md)）。

## [1.3-embedding-api] — 2026-11-25

- **破壞性變更**：Embedding 改為呼叫外部 OpenAI-compatible API（`EMBEDDING_BASE_URL` / `API_KEY` / `DIMENSION`），
  不再於本機載入 sentence-transformers 模型。更換模型或維度須重新 indexing。
- 新增 v1.2 Grid Optimizer（`evaluation/v12/optimizer/`，`top_k` × `score_threshold`）。
- 新增 SciFact 評估資料集與設定、外部語料（法務部全國法規資料庫）擷取 pipeline、`deploy.sh`。

## [1.2.1] — 2026-08-27

- 離線評估層加入 Cross-Encoder rerank；production `/api/retrieve` 不變。
  品質改善未正式成立，latency 不符合既有 SLO（見 [報告](docs/reports/v1.2.1/rerank-quality-evaluation-v1.2.1.md)）。

## [1.2] — 2026-07-24（tag `v1.2-llm-agent-mvp`）

- LLM-guided Retrieval Optimization Agent：有界迴圈、白名單參數、deterministic promotion gate、Fake Planner。

## [1.1] — 2026-07-22（tag `v1.1-retrieval-optimizer`）

- Human-in-the-loop Retrieval Optimizer：LLM 協助出題、人工審核、隔離檢索試驗、管理介面。

## [1.0] — 2026-07-19（tag `v1.0-rag-mvp`）

- RAG MVP：文件管理（PDF / Markdown / TXT、SHA-256 去重）、Qdrant 向量檢索、LLM 問答、Citation 驗證與雙層拒答。

[1.3.1]: https://github.com/lcmami/rag-knowledge-assistant/compare/v1.3.0...v1.3.1
[1.3.0]: https://github.com/lcmami/rag-knowledge-assistant/compare/v1.3-embedding-api...v1.3.0
[1.3-embedding-api]: https://github.com/lcmami/rag-knowledge-assistant/compare/v1.2.1...v1.3-embedding-api
[1.2.1]: https://github.com/lcmami/rag-knowledge-assistant/compare/v1.2-llm-agent-mvp...v1.2.1
[1.2]: https://github.com/lcmami/rag-knowledge-assistant/compare/v1.1-retrieval-optimizer...v1.2-llm-agent-mvp
[1.1]: https://github.com/lcmami/rag-knowledge-assistant/compare/v1.0-rag-mvp...v1.1-retrieval-optimizer
[1.0]: https://github.com/lcmami/rag-knowledge-assistant/releases/tag/v1.0-rag-mvp
