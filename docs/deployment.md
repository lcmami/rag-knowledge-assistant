# 部署指南

> 適用版本：v1.3.1。專案定位為**單機示範**：API 與管理介面沒有身分驗證，請勿直接暴露到公開網路。

本專案有兩種執行方式：

| 方式 | 適合 | Qdrant | API |
| --- | --- | --- | --- |
| **Docker Compose + `deploy.sh`**（建議） | 第一次試用、展示 | 容器 `qdrant/qdrant:v1.20.3` | 容器（Python 3.12） |
| **本機 venv** | 開發、跑測試 | 容器（自行啟動） | 本機 `uvicorn` |

兩種方式都需要一個 **OpenAI-compatible Embedding API**（`/v1/embeddings`）。v1.3 起 API 不在本機載入任何
Embedding 模型。已驗證的設定是本機 [Ollama](https://ollama.com/) 的 `bge-m3`（1024 維）。
LLM 為選填：未設定時文件管理與檢索可用，只有 `/api/query` 回 `503 LLM_NOT_CONFIGURED`。

---

## 1. 前置需求

| 需求 | 說明 |
| --- | --- |
| Docker | Linux：Docker Engine + compose plugin（`docker compose version`）；Windows / macOS：Docker Desktop |
| bash + curl | `deploy.sh` 使用。Windows 請用 **Git Bash**（Git for Windows 內附）或 WSL |
| Embedding API | 例如 Ollama：`ollama pull bge-m3` |
| 磁碟 | API image 約 0.8 GB（不含 torch）；Qdrant image 約 0.3 GB |

## 2. 準備 Embedding（Ollama 範例）

```bash
ollama pull bge-m3
curl http://localhost:11434/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model":"bge-m3","input":"E102 警報"}'
```

回應中的向量長度應為 1024。

**容器如何連到主機上的 Ollama**：`docker-compose.yml` 為 `api` 與 `optimizer-cli` 設定了
`extra_hosts: host.docker.internal:host-gateway`，因此 `.env` 一律寫 `http://host.docker.internal:11434/v1`。

| 主機 | 額外設定 |
| --- | --- |
| Windows / macOS（Docker Desktop） | 不需要 |
| Linux（Docker Engine） | Ollama 預設只聽 `127.0.0.1`，容器連不到。請讓它監聽所有介面，例如 `sudo systemctl edit ollama` 加入 `Environment="OLLAMA_HOST=0.0.0.0"` 後重啟；並確認防火牆允許 docker bridge 連入 11434 |

> `.env` 的 `EMBEDDING_BASE_URL` 若為 `localhost` / `127.0.0.1`，在容器內指向的是容器自己，
> `deploy.sh` 會直接拒絕並提示改用 `host.docker.internal`。

## 3. Docker Compose 部署（`deploy.sh`）

```bash
git clone https://github.com/lcmami/rag-knowledge-assistant.git
cd rag-knowledge-assistant
cp .env.example .env
```

編輯 `.env`，至少填入：

```dotenv
EMBEDDING_BASE_URL=http://host.docker.internal:11434/v1
EMBEDDING_API_KEY=ollama        # Ollama 不驗證，但不可留空
EMBEDDING_DIMENSION=1024
EMBEDDING_MODEL=bge-m3
EMBEDDING_QUERY_INSTRUCTION=    # bge-m3 不需要前綴

# 選填：LLM（任何 OpenAI-compatible Chat Completions）
LLM_BASE_URL=
LLM_API_KEY=
LLM_MODEL=
```

執行：

```bash
bash deploy.sh
```

`deploy.sh` 依序執行七個步驟，**任何一步失敗都以非 0 結束**並顯示原因（必要時附 API log），
只有全部通過才印出「部署完成」：

| 步驟 | 檢查內容 | 失敗時 |
| --- | --- | --- |
| 1 | `docker`、`docker compose`、Docker daemon、`curl` | 指出缺少哪個工具 |
| 2 | `.env` 是否存在 | 首次執行會由 `.env.example` 建立 `.env`，然後**停止**並要求填寫 |
| 3 | `EMBEDDING_BASE_URL` / `API_KEY` / `DIMENSION` 已填；維度為正整數；URL 不是 localhost | 指出哪一項無效。LLM 未設定只顯示提醒 |
| 4 | `docker compose build` → `up -d` | build 失敗即停止，不會啟動舊 image |
| 5 | 等待 `GET /health`（預設最多 180 秒，`DEPLOY_WAIT_SECONDS` 可調） | API 容器結束或逾時 → 顯示 log |
| 6 | `GET /ready`：`qdrant`、`collection`、`embedding`、`metadata_db` 皆為 ok | 顯示 `/ready` 內容與 log；`llm_config` 只提醒 |
| 7 | `POST /api/retrieve` 實際呼叫一次 Embedding API | 顯示 HTTP 狀態與回應（常見：Embedding 端點連不到） |

`.env` 以純文字解析（不會被 `source` 執行），可接受 Windows CRLF 換行與成對引號。

部署完成後：

- 前端：<http://localhost:8000/>（請從 `/` 開啟，不要直接開 `/static/index.html`）
- API 文件（Swagger）：<http://localhost:8000/docs>
- Qdrant Dashboard：<http://localhost:6333/dashboard>

### 不使用 `deploy.sh`

```bash
docker compose up -d --build
curl http://localhost:8000/ready
```

這樣做不會檢查 `.env`；Embedding 未設定時 API 仍會啟動，但 `/ready` 回 `503`（`"embedding": "not_configured"`）。

### 常用維運指令

```bash
docker compose ps
docker compose logs -f api
docker compose down            # 停止並移除容器，保留 volume（資料不會消失）
```

`docker compose down -v` 會**刪除**下列 volume 中的所有資料，請確認後再使用。

### Volume

Compose 專案名稱預設為目錄名稱，volume 實際名稱為 `<目錄名>_<volume>`（可用 `docker volume ls` 查看）。

| Volume | 掛載點 | 內容 |
| --- | --- | --- |
| `app_storage` | `/app/storage` | 上傳檔案、`metadata.db`（文件 Registry）、Optimizer DB 與 cache |
| `qdrant_data` | `/qdrant/storage` | 向量資料 |

v1.3.0 以前的 compose 另有 `hf_cache`（本機 Embedding 模型快取）。v1.3.1 已不再使用，但**不會自動刪除**；
確認不需要後可自行執行 `docker volume rm <目錄名>_hf_cache`。

### Optimizer CLI（選用）

`optimizer-cli` 服務只在 `--profile cli` 時建立，與 `api` 共用 image、`.env` 與 `app_storage`：

```bash
docker compose --profile cli run --rm optimizer-cli python -m scripts.seed_optimizer_ui_demo --output-dir storage/optimizer-demo
docker compose --profile cli run --rm optimizer-cli python -m evaluation.v11.search.cli --help
```

### Optimizer Demo（體驗 Retrieval Optimizer 介面）

Retrieval Optimizer 分頁只**唯讀**呈現離線 CLI 產生的結果；未設定資料來源時顯示「無資料」。
不想先跑完整評估流程，可用 seeder 產生的 **demo fixture**（`demo_fixture=true`，畫面會標示「非真實 production run」；
不建立 Qdrant collection、不呼叫 LLM、不會成為可 Apply 的結果）：

```bash
# 1. 在 app_storage volume 內產生三個 fixture DB
docker compose --profile cli run --rm optimizer-cli python -m scripts.seed_optimizer_ui_demo --output-dir storage/optimizer-demo

# 2. 在 .env 加入三個 read-only 路徑（容器內相對於 /app）
#    OPTIMIZER_SEARCH_DB_PATH=storage/optimizer-demo/optimizer-demo.search.db
#    OPTIMIZER_REVIEW_DB_PATH=storage/optimizer-demo/optimizer-demo.review.db
#    OPTIMIZER_DEPLOYMENT_DB_PATH=storage/optimizer-demo/optimizer-demo.deployment.db

# 3. 重新建立 api 容器以套用 .env
docker compose up -d
```

開啟 <http://localhost:8000/> 的「Retrieval Optimizer」分頁，即可看到 Overview、Search Results、Human Review、Deployment
四個子分頁（`GET /api/optimizer/overview` 回 `"is_demo_fixture": true`）。不再需要時，把三個路徑清空並再執行一次 `docker compose up -d`。
本機 venv 的做法相同：`python -m scripts.seed_optimizer_ui_demo --output-dir evaluation/demo`，路徑改為 `evaluation/demo/...`。

> 以上流程已於 2026-12-08 在獨立 Compose 專案（`-p`，獨立 volume）以 v1.3.1 程式實際驗證。

## 4. 本機 venv（開發）

需要 Python 3.11 以上（CI 測試 3.11 / 3.12 / 3.13）。

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell：.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Qdrant 仍以容器執行（與 compose 相同版本）
docker run -d --name qdrant -p 6333:6333 -v qdrant_local:/qdrant/storage qdrant/qdrant:v1.20.3

cp .env.example .env
# EMBEDDING_BASE_URL=http://localhost:11434/v1（本機執行時用 localhost）
uvicorn app.main:app --reload
```

`.env.example` 的 `QDRANT_URL=http://localhost:6333` 與相對路徑 `storage/...` 即為本機用的預設值；
Docker Compose 會以服務環境變數把 `QDRANT_URL` 覆寫成 `http://qdrant:6333`。

## 5. 啟動行為與錯誤

| 狀況 | 結果 |
| --- | --- |
| Embedding 三項任一未填 | API 正常啟動；`/ready` 503、`embedding: not_configured`；上傳、檢索、問答不可用 |
| Embedding 已設定但 Qdrant 連不到 | 啟動失敗（startup 需建立 / 檢查 collection） |
| 既有 collection 維度 ≠ `EMBEDDING_DIMENSION` | 啟動失敗（`COLLECTION_MISMATCH`），不會覆寫既有向量。改用新的 `QDRANT_COLLECTION` 或重建 |
| Embedding API 執行期連不到 | 上傳、`/api/retrieve`、`/api/query` 回 `EMBEDDING_ERROR` |
| 問題超過字元上限 | `422`。上限 = `EMBEDDING_MAX_TOKENS`（預設 480）− `EMBEDDING_QUERY_INSTRUCTION` 長度 |
| 在 Embedding 未設定時上傳過文件 | 該文件狀態為 `failed`；補上設定後直接重新上傳同一檔案即可（v1.3.1 起沿用原 `document_id` 重試；v1.3.0 需先刪除再上傳） |
| LLM 未設定 | `/api/query` 回 `503 LLM_NOT_CONFIGURED`，其他功能正常；`/ready` 因 `llm_config: error` 回 `503` 屬預期 |

`/ready` 的 `embedding` 只檢查設定是否完整，不會每次呼叫 Embedding API；`deploy.sh` 第 7 步負責實際驗證一次。

## 6. 自 v1.3.0 升級

1. **確認目前 Qdrant 版本**。v1.3.0 的 compose 使用 `qdrant/qdrant:latest`；v1.3.1 固定為 `v1.20.3`
   （v1.3.0 驗收實測版本）。執行 `docker compose images qdrant` 查看目前版本：若**高於** v1.20.3，
   請把 `docker-compose.yml` 的 image 改成目前版本再升級，避免舊版 Qdrant 讀取新版格式的資料。
2. 取得 v1.3.1 程式後重新部署：`bash deploy.sh`（會重建 image）。
3. `.env` 不需修改即可沿用。v1.3.1 起 `EMBEDDING_DIMENSION=`（空白）視為未設定，不再造成啟動錯誤。
4. **Embedding fingerprint 相容性**：v1.3.1 修正 fingerprint 的 provider 標示並納入 endpoint
   （不含 API key），因此：
   - v1.3.0 以前建立的離線評估 embedding cache 不會再被命中，會重新計算；舊 cache 檔案保留、不刪除。
   - 若有事先記錄的 `expected_embedding_fingerprint_hash`（Optimizer apply 的資格檢查），需以 v1.3.1 重新取得。
   - 同一模型經不同位址存取（例如容器內 `host.docker.internal` 與主機 `localhost`）會使用不同 cache。
   - Qdrant 中的正式向量**不受影響**，不需要重新 indexing；rollback 行為不變。
5. 不再使用的 `hf_cache` volume 保留在主機上，可自行刪除（見上文）。
6. 升級後 `failed` 狀態的文件可直接重新上傳同一檔案重試，不需先刪除。

此流程已在獨立環境（沿用 v1.3.0 建立的 volume）實際驗證，見
[v1.3.1 驗收紀錄 §8](history/v1.3/acceptance-v1.3.1.md#8-自-v130-升級驗證)。

## 7. Windows 注意事項

- 在 **Git Bash** 執行 `bash deploy.sh`。PowerShell / cmd 無法直接執行。WSL 也可以，但需能使用 Docker Desktop 的 docker CLI。
- `.gitattributes` 讓 `*.sh`、`Dockerfile`、`docker-compose.yml`、`.env.example` 以 LF 簽出。
  若是 v1.3.1 之前 clone 且 `core.autocrlf=true`，`deploy.sh` 可能仍是 CRLF（bash 會報 `$'\r': command not found`）。
  可在 Git Bash 執行 `sed -i 's/\r$//' deploy.sh`，或重新 clone。
- `.env` 用記事本存成 CRLF 不影響 `deploy.sh` 的檢查。
- Windows 原生 `curl.exe` 會把命令列上的中文轉成系統碼頁（非 UTF-8），以 `-d '{"question":"中文"}'` 呼叫 API 會得到 `400`。
  請改用前端、Swagger UI（<http://localhost:8000/docs>），或由 stdin 傳送 UTF-8 body：
  `printf '%s' '{"question":"E102 警報代表什麼？"}' | curl -H "Content-Type: application/json" --data-binary @- http://localhost:8000/api/retrieve`
