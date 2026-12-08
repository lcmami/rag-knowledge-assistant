# Factory RAG 知識助理（Factory RAG Assistant）

[![CI](https://github.com/lcmami/rag-knowledge-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/lcmami/rag-knowledge-assistant/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![Version](https://img.shields.io/badge/version-1.3.1-informational)

> **English summary.** A self-hostable RAG knowledge assistant for (fictional) smart-manufacturing documents,
> built with FastAPI, Qdrant and any OpenAI-compatible embedding / LLM endpoint. Beyond the usual
> upload → retrieve → answer loop with **citation validation and two-layer refusal**, it ships a
> **retrieval evaluation and optimization workflow**: LLM-assisted dataset authoring with human review,
> isolated retrieval trials, hard constraints and Pareto selection, guarded alias deployment, and a
> **bounded LLM agent whose proposals are judged only by a deterministic gate** — the LLM proposes,
> it never decides whether its own proposal wins. Runs with Docker Compose; all sample data is fictional.

可用 Docker Compose 一鍵啟動的智慧製造文件 RAG 作品集專案：文件管理、向量檢索、LLM 問答、
**Citation 驗證與雙層拒答**，之上再疊一套**檢索評估與最佳化流程**（v1.1 人工審核閉環、
v1.2 有界 LLM Agent、v1.2.1 離線 Cross-Encoder Rerank）。Embedding 與 LLM 皆為 OpenAI-compatible
端點，不綁定特定供應商。

<p align="center">
  <img src="docs/screenshots/v1.0/08-real-rag-e102.png" alt="RAG 問答：E102 警報，回答附引用來源" width="440" />
  <img src="docs/screenshots/v1.1/search-comparison.png" alt="Retrieval Optimizer：候選設定比較與逐題差異（demo）" width="440" />
</p>

---

## 為什麼不只是另一個 RAG Demo

建立可靠 RAG 的隱性成本不只是 Vector DB 或 API，而是**人工閱讀文件、設計 Chunking、
建立評估問題、綁定 Evidence、執行測試與反覆診斷 Retrieval Failure**：

```text
閱讀大量文件 → 找出值得測試的知識點 → 設計可回答／不可回答／易混淆案例
  → 綁定正確的文件證據 → 執行檢索測試 → 依失敗案例再回頭補充資料
```

本專案把這條迴圈變成受控、可稽核的流程 —— 而且**LLM 只提出假設與設定，不決定自己的提案是否勝出**。
勝負一律由人工審核過的資料集、Metrics、Constraints 與 deterministic gate 判定；**候選被拒絕是有效結果**。

## 重點成果

| 項目 | 結果 | 條件與出處 |
| --- | --- | --- |
| RAG 端到端（真實 Provider） | 回答附有效 Citation；無關問題由第一層 Threshold 拒答、不呼叫 LLM；文件不存在的事實拒答不猜測 | v1.0 與 v1.3.0 各以外部 Provider 驗收 —— [v1.0](docs/history/v1.0/runtime-verification.md)、[v1.3.0](docs/history/v1.3/runtime-verification-v1.3.0.md) |
| 檢索評估（歷史） | v1.0 20 題：Hit@1 = 1.0；v1.1 15 案例（含易混淆與不可回答）：Hit@1 = 0.7273 | **v1.0–v1.1 以本機 `bge-small-zh-v1.5` 量測**，兩組題庫不同、不可直接比較 —— [reports](docs/reports/README.md) |
| LLM Agent 安全性 | 真實 LLM 提案 → 隔離試驗 → 被 deterministic gate 拒絕；不 Apply、不切 alias、無殘留 collection | v1.2 驗收 —— [runtime acceptance](docs/history/v1.2/runtime-acceptance.md) |
| 離線 Rerank 評估 | 品質訊號有前景但未證實；p95 866 ms，約為既有 86 ms SLO 的 10 倍 → **不進 production** | v1.2.1（本機 Embedding、loopback Qdrant）—— [rerank design](docs/design/v1.2.1-rerank-design.md) |
| 測試 | 1307 unit · 59 integration · 5 LLM smoke · 8 Playwright E2E | v1.3.1 實際執行結果見 [testing](docs/testing.md) 與 [v1.3.1 驗收](docs/history/v1.3/acceptance-v1.3.1.md) |

> 歷史數值皆標明其版本與 Embedding 模型；v1.3 起 Embedding 改為外部 API，這些數值無法在目前 `main` 重現，
> 也不代表目前設定的效能（見 [docs/reports/](docs/reports/README.md)）。

---

## Quick Start

### 需求

- Docker（Linux：Docker Engine + Compose v2；Windows／macOS：Docker Desktop）
- 一個 **OpenAI-compatible Embedding API**（必填）。最簡單的本機選項是 [Ollama](https://ollama.com/)：

  ```bash
  ollama pull bge-m3          # 約 1.2 GB；1024 維
  ```

- LLM（選填）：任何 OpenAI-compatible Chat Completions 端點。未設定時檢索仍可用，只有 `/api/query` 停用。

### 1. 設定 `.env`

```bash
cp .env.example .env        # Windows PowerShell：Copy-Item .env.example .env
```

編輯 `.env`，至少填入 Embedding 三項（以本機 Ollama 為例；Docker 內要用 `host.docker.internal` 連回主機）：

```dotenv
EMBEDDING_BASE_URL=http://host.docker.internal:11434/v1
EMBEDDING_API_KEY=ollama
EMBEDDING_DIMENSION=1024
```

`.env.example` 已預設 `EMBEDDING_MODEL=bge-m3`、`EMBEDDING_QUERY_INSTRUCTION=`（空）。
要啟用問答再填 `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL`。`.env` 不進版控。

### 2. 啟動

```bash
bash deploy.sh              # Linux / macOS / Windows Git Bash
```

`deploy.sh` 會檢查 docker／compose／curl 與 `.env` 的 Embedding 設定 → build → 啟動 → 等待 `/health`
→ 檢查 `/ready` → 以 `/api/retrieve` 確認容器連得到 Embedding 端點；任何一步失敗都會以非 0 結束並印出 API log，
**只有全部通過才會顯示「部署完成」**。也可以直接 `docker compose up --build -d`。

### 3. 第一次查詢

開啟 <http://localhost:8000/>，在「文件管理」上傳 `sample_docs/` 內的文件，再到「向量檢索」或「RAG 問答」輸入
`設備出現 E102 警報代表什麼？`。或用 API：

```bash
curl -F "file=@sample_docs/equipment_alarm_manual.md" http://localhost:8000/api/documents
curl -H "Content-Type: application/json" -d '{"question":"E102 警報代表什麼？"}' http://localhost:8000/api/retrieve
curl -H "Content-Type: application/json" -d '{"question":"E102 警報代表什麼？"}' http://localhost:8000/api/query   # 需設定 LLM
```

> Windows 的 `curl.exe` 會把命令列上的中文轉成系統碼頁（非 UTF-8），API 會回 `400`。請改用前端、
> <http://localhost:8000/docs>，或改由 stdin 傳送：
> `printf '%s' '{"question":"E102 警報代表什麼？"}' | curl -H "Content-Type: application/json" --data-binary @- http://localhost:8000/api/retrieve`

| 情況 | 行為 |
| --- | --- |
| Embedding 未設定 | API 仍會啟動；`/ready` 回 503（`embedding: not_configured`）；上傳／檢索／問答回 `500 EMBEDDING_ERROR` |
| LLM 未設定 | `/ready` 回 503（`llm_config: error`）屬**預期**；`/api/query` 回 `503 LLM_NOT_CONFIGURED`，其餘功能正常 |
| 問題過長 | 超過 `EMBEDDING_MAX_TOKENS` − query instruction 長度（預設 480 字）回 `422` |
| 更換 Embedding 模型或維度 | 必須重新 indexing；既有 collection 維度不符時 API 拒絕啟動，請改用新的 `QDRANT_COLLECTION` |

本機 venv 開發、Windows 細節、volume 與升級說明見 **[部署說明](docs/deployment.md)** 與
**[Developer Guide](docs/developer-guide.md)**。

---

## 架構

```mermaid
flowchart TD
    subgraph Client[前端 · Vanilla JS]
        UI[文件管理 · 向量檢索 · RAG 問答 · Retrieval Optimizer]
    end

    subgraph API[FastAPI]
        H["/health · /ready"]
        D["/api/documents"]
        R["/api/retrieve（不呼叫 LLM）"]
        Q["/api/query（RAG）"]
        O["/api/optimizer/*（唯讀報表 · 預設停用的 Admin）"]
    end

    subgraph Core[核心服務]
        LOAD[DocumentLoader / PdfLoader]
        SPLIT[TextSplitter]
        EMB[EmbeddingService<br/>OpenAI-compatible API]
        RET[RetrievalService<br/>Threshold 過濾]
        RAG[RagService<br/>雙層拒答 + Citation 驗證]
        LLM[LLMClient<br/>OpenAI-compatible]
    end

    subgraph Store[持久化]
        SQLITE[(SQLite)]
        QDRANT[(Qdrant)]
        FILES[(Upload storage)]
    end

    UI --> H & D & R & Q & O
    D --> LOAD --> SPLIT --> EMB
    D --> SQLITE & QDRANT & FILES
    R --> RET --> EMB & QDRANT
    Q --> RAG --> RET
    RAG --> LLM
```

- **RAG 核心（v1.0）**：MD／TXT／PDF 解析與 SHA-256 去重、結構化 Chunking、Top-K + Threshold 過濾、
  後端組裝 Sources、無效 Citation fail-closed、第一層（Threshold）與第二層（LLM 語意）拒答。
- **Retrieval Optimizer（v1.1）**：LLM 出題 → 人工審核 → 版本化資料集（tune／validation／test）→ 隔離 Trial
  → Hard Constraints → Pareto → 人工確認後以 alias 原子切換；Admin API 預設停用、所有寫入需 typed confirmation。
  → [架構](docs/design/v1.1-retrieval-optimizer-architecture.md) · [需求](docs/design/v1.1-retrieval-optimizer-requirements.md)
- **LLM-guided Agent（v1.2）**：有界迴圈；Strict Validator（8 項政策）→ Candidate Trial → Probe 比較 →
  deterministic promotion gate。LLM 只看得到 tune 逐題資料與 validation 的 coarse gate。
  → [設計](docs/design/v1.2-agent-design.md)
- **離線 Rerank（v1.2.1）**：Cross-Encoder 只在 evaluation 層；production `/api/retrieve` 維持 dense-only。
- **Embedding API（v1.3）**：改用外部 OpenAI-compatible Embedding、Grid Optimizer（library）、SciFact 評估資料集。

各版本變更見 **[CHANGELOG](CHANGELOG.md)**；完整 API 見 **[API Reference](docs/api-reference.md)**。

### 技術棧

| 層面 | 技術 |
| --- | --- |
| Web / API | FastAPI + Uvicorn（Python ≥ 3.11） |
| 前端 | HTML + CSS + Vanilla JavaScript（無框架） |
| Embedding / LLM | OpenAI Python SDK，指向任何 OpenAI-compatible 端點（已驗證：Ollama `bge-m3`、Groq） |
| 向量資料庫 | Qdrant `v1.20.3`（Cosine） |
| 文件 metadata | SQLite |
| PDF 解析 | PyMuPDF |
| 測試 | pytest、Playwright、GitHub Actions |
| 部署 | Docker Compose（API + Qdrant + 持久化 volumes） |

---

## 測試

```bash
pip install -e ".[dev]"
pytest tests/unit                       # 不需任何外部服務（CI 執行）
pytest tests/integration -m integration # 需 Qdrant + Embedding API；缺少前置條件即失敗
pytest tests/integration -m llm_integration   # 另需 LLM_* 環境變數
npm ci && npx playwright install chromium && npx playwright test   # E2E（API 以 mock 隔離）
```

外部公開 API 的契約測試只在 `-m external_api` 明確要求時執行。測試分層、前置條件與最新執行結果見
**[docs/testing.md](docs/testing.md)**。

---

## 已知限制（摘要）

1. Production 檢索為純向量（dense-only）；Cross-Encoder rerank 只在離線評估層，且延遲不符既有 SLO。
2. `RETRIEVAL_SCORE_THRESHOLD=0.55` 是以 `bge-small-zh-v1.5` 校準的值，**未對 `bge-m3` 或其他模型重新校準**。
3. `count_tokens` 以字元數近似，非模型 tokenizer；文件 chunk 實際上限約 480 字元。
4. 評估資料集規模小，示範推薦設定仍為 `Apply blocked`；Agent 證明的是迴圈與拒絕行為正確，而非品質改善。
5. 管理介面定位為單機本地管理，**沒有身分驗證**，不應直接暴露於公開網路。

完整清單（依版本）見 **[docs/known-limitations.md](docs/known-limitations.md)**。
範例文件皆為作品集示範建立的**虛構資料**，不代表任何真實公司或設備。

---

## 文件

| 對象 | 從這裡開始 |
| --- | --- |
| 第一次使用 | 本頁 Quick Start → [部署說明](docs/deployment.md) |
| 呼叫 API | [API Reference](docs/api-reference.md) |
| 開發與維護 | [Developer Guide](docs/developer-guide.md) · [Testing](docs/testing.md) · [CHANGELOG](CHANGELOG.md) |
| 設計與歷史 | [文件索引 docs/README.md](docs/README.md)（現行／設計／計畫／歷史紀錄／實驗報告） |

## 授權

本專案程式碼的授權條款**尚未指定**。Repository 內的第三方資料（SciFact：以 CC BY-NC 2.0 保守標示，各發布管道標示不一致；
MOJ 全國法規資料庫：政府資料開放授權條款第 1 版）與相依套件（含 AGPL-3.0 的 PyMuPDF）適用其各自授權，
見 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
