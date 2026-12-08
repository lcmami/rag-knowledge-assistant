# Factory RAG 知識助理

[![CI](https://github.com/lcmami/rag-knowledge-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/lcmami/rag-knowledge-assistant/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![Version](https://img.shields.io/badge/version-1.3.1-informational)
![Deploy](https://img.shields.io/badge/deploy-Docker%20Compose-2496ED)

**可自架的智慧製造文件 RAG 知識助理：回答附引用、找不到就拒答；檢索設定由人工審核的資料集評估，LLM Agent 只能提案，上線由人決定。**

*Self-hostable RAG assistant for manufacturing documents, with a human-in-the-loop retrieval optimizer and a propose-only LLM agent. Any OpenAI-compatible embedding / LLM endpoint. All sample data is fictional.*

<p align="center">
  <img src="docs/screenshots/v1.3.1/real-04-rag-e102.png" alt="RAG 問答：回答 E102 警報處理步驟，並附 [S1] [S2] [S5] 引用與原文段落" width="820" />
  <br />
  <sub>RAG 問答（v1.3.1，真實執行：Ollama <code>bge-m3</code> + Groq <code>openai/gpt-oss-20b</code>，<code>sample_docs/</code>）——回答附引用編號，來源由後端依檢索結果組裝</sub>
</p>

---

## 為什麼不只是另一個 RAG Demo

| 常見做法的痛點 | 本專案的做法 |
| --- | --- |
| 引用的段落不存在或對不上 | 來源由後端依檢索結果組裝；LLM 引用無效來源時 **fail-closed** |
| 文件裡沒有的事，模型照樣編答案 | **雙層拒答**：分數未過門檻直接拒答、不呼叫 LLM；通過後再由 LLM 判斷證據是否足夠 |
| Chunking、Top-K、Threshold 靠感覺調整 | 以**版本化評估資料集**（tune／validation／test）在隔離 collection 比較候選設定 |
| LLM 大量生成評估題目，品質無人把關 | LLM 只產生**候選題目**，逐題經人工接受／修改／拒絕並綁定證據 |
| 讓 AI Agent 自己調參、自己宣布成功 | **LLM 只提案，不裁判**：嚴格驗證後由 deterministic gate 判定勝負；被拒絕是有效結果 |
| 新設定直接覆蓋線上索引 | 獨立 collection 建置，人工輸入確認字串後以 **Qdrant alias 原子切換**，可 rollback |

其他：Markdown／TXT／PDF 上傳與 SHA-256 去重、`/health`／`/ready` 分項健康檢查、Optimizer 唯讀管理介面、Admin 寫入預設停用且全程 append-only audit。

---

## Retrieval Optimizer：人工把關的最佳化閉環

```mermaid
flowchart TB
    GEN["① LLM 協助產生候選題目"] --> REVIEW["② 人工審核<br/>接受 · 修改 · 拒絕 · 綁定文件證據"]
    REVIEW --> DS[("③ 版本化資料集<br/>tune · validation · test")]
    DS --> TRIAL["④ 隔離試驗<br/>每組候選設定使用獨立 collection"]
    TRIAL --> SELECT["⑤ Hard Constraints + Pareto 篩選"]
    SELECT --> ELIG{{"⑥ Apply 資格檢查"}}
    ELIG -->|不符合| BLOCK["Apply blocked<br/>列出原因"]
    ELIG -->|符合| HUMAN["⑦ 人工確認<br/>輸入完整確認字串"]
    HUMAN --> ALIAS["⑧ Qdrant alias 原子切換<br/>可 rollback"]

    classDef human fill:#DCFCE7,stroke:#16A34A,color:#111
    classDef llm fill:#FEF3C7,stroke:#D97706,color:#111
    classDef stop fill:#FEE2E2,stroke:#DC2626,color:#111
    class REVIEW,HUMAN human
    class GEN llm
    class BLOCK stop
```

> 綠色為人工決策點、黃色為 LLM 參與的步驟。試驗指標含 Recall@K、MRR、nDCG、不可回答誤答率與延遲；長時間搜尋只在 CLI 執行，不影響線上問答。

## Optimization Agent：LLM 只提案，不裁判

```mermaid
flowchart TB
    CTX["受控 Context<br/>tune 失敗案例 · 指定文件片段 · 上一輪探針比較"] --> PROP["LLM 提出診斷、設定提案與探針問題"]
    PROP --> VAL{{"嚴格 JSON 解析 + Validator<br/>白名單 · 界限 · 變更數 · 去重 · 錨點驗證"}}
    VAL -->|不合法| REJ["記錄拒絕<br/>不執行試驗"]
    VAL -->|合法| TRIAL["隔離 Candidate Trial<br/>以人工審核資料集評分<br/>Parent / Candidate 探針比較"]
    TRIAL --> GATE{{"Deterministic Gate<br/>Validation Hard Constraints + Comparator"}}
    GATE -->|勝出| PROMO["成為下一輪 Parent"]
    GATE -->|未勝出| KEEP["保留原 Parent<br/>清理 Candidate collection"]
    REJ & PROMO & KEEP --> NEXT["回到第一步進入下一輪<br/>或依預算上限停止"]

    classDef llm fill:#FEF3C7,stroke:#D97706,color:#111
    classDef gate fill:#DBEAFE,stroke:#2563EB,color:#111
    class CTX,PROP llm
    class VAL,GATE gate
```

> 黃色為 LLM 能看到與產出的部分；藍色為不經 LLM 的程式判定。

- **有界**：回合數、LLM 呼叫次數、連續被拒次數皆有硬性上限。
- **資訊隔離**：LLM 只看得到 tune 的逐題失敗；validation 只給 `pass／fail`，test 完全隱藏。
- **打平不算贏**：品質指標完全相同、只能靠 config hash 排序時判定為未勝出。
- **不自動上線**：Agent 不 Apply、不發布資料集、不碰正式 collection；是否上線仍走上一張圖的人工流程。

設計細節：[Optimizer 需求](docs/design/v1.1-retrieval-optimizer-requirements.md) ·
[Optimizer 架構](docs/design/v1.1-retrieval-optimizer-architecture.md) ·
[Agent 設計](docs/design/v1.2-agent-design.md)

---

## 產品介面

| | |
| :---: | :---: |
| <img src="docs/screenshots/v1.3.1/real-02-retrieval-e102.png" alt="向量檢索：E102 問題命中 5 筆，顯示分數與原文段落" width="100%" /> | <img src="docs/screenshots/v1.3.1/real-05-rag-not-in-docs.png" alt="RAG 問答：文件中不存在的保固期問題被系統拒答" width="100%" /> |
| **向量檢索**（真實執行，未設定 LLM）：分數與原文段落 | **拒答**（真實執行）：文件沒有的事實不猜測，來源為空 |
| <img src="docs/screenshots/v1.3.1/demo-01-optimizer-overview.png" alt="Optimizer Overview：資料集覆蓋、搜尋狀態與 Apply 資格（demo fixture）" width="100%" /> | <img src="docs/screenshots/v1.3.1/demo-04-deployment-blocked.png" alt="Deployment：Admin write 停用、Apply blocked 與原因（demo fixture）" width="100%" /> |
| **Optimizer Overview**（demo fixture）：覆蓋缺口、Apply 資格 | **Deployment**（demo fixture）：Apply blocked 並列出原因 |

<details>
<summary>更多畫面：文件管理、無關問題、Search Results、Human Review</summary>

| | |
| :---: | :---: |
| <img src="docs/screenshots/v1.3.1/real-01-documents.png" alt="文件管理：sample_docs 5 份文件皆 indexed" width="100%" /> | <img src="docs/screenshots/v1.3.1/real-03-retrieval-unrelated.png" alt="向量檢索：無關問題沒有結果通過 threshold" width="100%" /> |
| 文件管理（真實執行） | 無關問題 0 筆通過門檻（真實執行） |
| <img src="docs/screenshots/v1.3.1/demo-02-search-results.png" alt="Search Results：候選設定表（demo fixture）" width="100%" /> | <img src="docs/screenshots/v1.3.1/demo-03-human-review.png" alt="Human Review：審核工作階段（demo fixture）" width="100%" /> |
| Search Results（demo fixture） | Human Review（demo fixture） |

</details>

> **真實執行**：2026-12-08 於獨立環境以 v1.3.1 程式、`sample_docs/`、Ollama `bge-m3` 與 Groq `openai/gpt-oss-20b` 實際執行；分數與延遲僅為畫面示範，非效能評估。
> **Demo fixture**：Optimizer 畫面資料由 seeder 產生（畫面上方已標示），不是真實的搜尋或部署結果。
> 擷取環境與重現方式見 [docs/screenshots/](docs/screenshots/README.md)；v1.0／v1.1 歷史截圖保留於 `docs/history/`。

---

## Quick Start

**需求**：Docker（含 Compose v2）、Git，以及一個 OpenAI-compatible **Embedding API**。以下以本機 [Ollama](https://ollama.com/) 為例。

**1. 取得程式並準備 Embedding**

```bash
git clone https://github.com/lcmami/rag-knowledge-assistant.git
cd rag-knowledge-assistant
ollama pull bge-m3
cp .env.example .env
```

**2. 在 `.env` 填入 Embedding 設定**（必填）

```dotenv
# Docker Compose 內連到主機上的 Ollama；本機 venv 開發改用 http://localhost:11434/v1
EMBEDDING_BASE_URL=http://host.docker.internal:11434/v1
EMBEDDING_API_KEY=ollama            # Ollama 不驗證 key，但不可留空
EMBEDDING_DIMENSION=1024            # 必須與模型輸出維度一致
EMBEDDING_MODEL=bge-m3
EMBEDDING_QUERY_INSTRUCTION=        # bge-m3 不需要 query 前綴
```

更換模型或維度後須重新 indexing；預設門檻 `RETRIEVAL_SCORE_THRESHOLD=0.55` 未針對 `bge-m3` 重新校準。

**3. 啟動**

```bash
bash deploy.sh        # Windows 請在 Git Bash 執行
```

腳本會檢查設定、建置並啟動服務，確認 `/ready` 與 Embedding 端點皆可用後才顯示「部署完成」。

**4. 未設定 LLM：文件管理與向量檢索**

開啟 <http://localhost:8000/>：

1. 「文件管理」上傳 [`sample_docs/`](sample_docs/) 中的文件。
2. 「向量檢索」輸入 `設備出現 E102 警報時，應該如何處理？`，查看命中段落與分數；輸入無關問題則不會有結果通過門檻。

此時頁首顯示「LLM 未設定」，`/api/query` 回 `503 LLM_NOT_CONFIGURED`，其他功能正常。

**5. 設定 LLM 後：RAG 問答**

在 `.env` 加入任一 OpenAI-compatible Chat Completions 端點（以下為 v1.3.1 驗收使用的 Groq 設定），再執行一次 `bash deploy.sh`：

```dotenv
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_API_KEY=<your-key>
LLM_MODEL=openai/gpt-oss-20b
LLM_MAX_TOKENS=4000                 # reasoning model 在預設 1000 時可能於思考階段用完 token
```

「RAG 問答」輸入同一問題，回答會附 `[S1]` 等引用；問文件中沒有的事實（例如保固期）會拒答。

**6. 體驗 Retrieval Optimizer（選用）**

Optimizer 分頁只唯讀呈現離線 CLI 的結果。可先用內建 demo fixture 體驗介面（不建立 collection、不呼叫 LLM）：
步驟見 [部署指南：Optimizer Demo](docs/deployment.md#optimizer-demo體驗-retrieval-optimizer-介面)；
以真實資料執行評估與 Agent 見 [Developer Guide](docs/developer-guide.md)。

> [!WARNING]
> API 與管理介面**沒有身分驗證**，定位為單機本地使用，**請勿直接暴露於公開網路**。
> 需要遠端存取時，請自行加上反向代理與驗證，或只透過 VPN／SSH tunnel 使用。

API 文件位於 <http://localhost:8000/docs>。不使用 `deploy.sh` 的方式、本機 venv、啟動錯誤排除、Windows 注意事項與版本升級見
**[部署指南](docs/deployment.md)**。

---

## 系統架構

```mermaid
flowchart TB
    UI["瀏覽器前端<br/>文件管理 · 向量檢索 · RAG 問答 · Retrieval Optimizer"]
    CLI["離線評估 CLI<br/>人工審核出題 · Optimizer Search · Optimization Agent"]
    API["FastAPI<br/>/api/documents · /api/retrieve · /api/query · /api/optimizer"]
    CORE["核心服務<br/>解析 · 切分 · 索引 · 門檻檢索 · 雙層拒答 · Citation 驗證"]
    EXT["OpenAI-compatible 端點<br/>Embedding API · LLM API"]
    QD[("Qdrant<br/>正式 collection + alias<br/>optimizer_ 隔離 collection")]
    SQL[("SQLite + 檔案儲存<br/>文件 · 審核 · 搜尋 · 部署紀錄")]

    UI --> API
    API --> CORE
    CORE --> EXT
    CORE --> QD
    API --> SQL
    CLI --> EXT
    CLI -->|隔離試驗| QD
    CLI --> SQL
    API -.->|人工確認後切換 alias| QD
```

| 層面 | 技術 |
| --- | --- |
| API | Python 3.11+ · FastAPI · Uvicorn |
| 前端 | HTML · CSS · Vanilla JavaScript（無框架、無建置步驟） |
| Embedding / LLM | OpenAI Python SDK，指向任何 OpenAI-compatible 端點（已驗證：Ollama `bge-m3`、Groq） |
| 向量資料庫 | Qdrant `v1.20.3`（Cosine、collection alias） |
| Metadata | SQLite |
| 文件解析 | PyMuPDF（PDF）、Markdown／純文字 |
| 測試與 CI | pytest · Playwright · GitHub Actions |
| 部署 | Docker Compose（API + Qdrant + 持久化 volume）· `deploy.sh` |

API 端點與錯誤碼見 [API Reference](docs/api-reference.md)；專案結構、環境變數與評估 CLI 見 [Developer Guide](docs/developer-guide.md)。

---

## 工程成果

### 工程驗收（v1.3.1）

| 項目 | 結果 | 出處 |
| --- | --- | --- |
| Docker image 體積 | **1.3 GB → 774 MB**：移除建置用的 `build-essential`、`.dockerignore` 排除文件／測試產物／本機資料；Qdrant 固定 `v1.20.3` | [CHANGELOG](CHANGELOG.md) · [v1.3.1 驗收 §1](docs/history/v1.3/acceptance-v1.3.1.md#1-環境) |
| 跨平台測試 | GitHub Actions（Ubuntu）× Python 3.11／3.12／3.13 + Windows 開發機；CI 抓到一項只在 Linux 出現的模型路徑判斷缺陷，修正後於 Windows venv 與 Linux 容器皆通過 | [v1.3.1 驗收 §6.5](docs/history/v1.3/acceptance-v1.3.1.md#65-github-actions-首次執行發現的平台相依錯誤已修正) |
| 乾淨部署 | 以 `git archive` 匯出的乾淨副本、獨立 Compose 專案，依 README 從零部署；含 `.env` 缺漏時的失敗路徑與真實 Provider 的 RAG／拒答 | [v1.3.1 驗收 §2–3](docs/history/v1.3/acceptance-v1.3.1.md#2-部署流程readme-quick-start) |
| 升級驗收 | 沿用 v1.3.0 建立的 volume 升級至 v1.3.1：文件、Qdrant points、檢索結果與 score、RAG 回答皆與升級前一致；新上傳正常（Windows Docker Desktop、`sample_docs`） | [v1.3.1 驗收 §8](docs/history/v1.3/acceptance-v1.3.1.md#8-自-v130-升級驗證) |

### 測試（v1.3.1 實際執行結果）

| 層級 | 完整環境（Windows 開發機，本機服務） | GitHub Actions CI（Ubuntu） |
| --- | --- | --- |
| Unit | **1307 passed**（Python 3.14，含 `[rerank]`／torch） | 3.11／3.12／3.13 各 **1301 passed, 6 skipped**（6 項需 torch，CI 不安裝） |
| Integration | **59 passed**（Docker Qdrant v1.20.3 + Ollama `bge-m3`） | 不執行（需外部服務） |
| LLM smoke | **5 passed**（Groq `openai/gpt-oss-20b`） | 不執行（需 API key） |
| E2E（Playwright，API mock） | **8 passed** | **8 passed** |
| Docker build + 啟動 smoke | 通過 | **pass** |

External API 測試（6 項，法規資料庫）本版未執行。完整環境數字見 [testing](docs/testing.md)，CI 為 PR #11 run `47849739578`。

### 實驗紀錄（歷史）

| 項目 | 結果 | 條件與出處 |
| --- | --- | --- |
| RAG 端到端（真實 Provider） | 回答附有效 Citation；無關問題由第一層 Threshold 拒答、不呼叫 LLM；文件不存在的事實拒答不猜測 | v1.0 與 v1.3.0 各以外部 Provider 驗收 —— [v1.0](docs/history/v1.0/runtime-verification.md)、[v1.3.0](docs/history/v1.3/runtime-verification-v1.3.0.md) |
| 檢索評估 | v1.0 20 題：Hit@1 = 1.0；v1.1 15 案例（含易混淆與不可回答）：Hit@1 = 0.7273 | **v1.0–v1.1 以本機 `bge-small-zh-v1.5` 量測**，兩組題庫不同、不可直接比較 —— [reports](docs/reports/README.md) |
| LLM Agent 安全性 | 真實 LLM 提案 → 隔離試驗 → 被 deterministic gate 拒絕；不 Apply、不切 alias、無殘留 collection | v1.2 驗收 —— [runtime acceptance](docs/history/v1.2/runtime-acceptance.md) |
| 離線 Rerank 評估 | 品質訊號有前景但未證實；p95 866 ms，約為既有 86 ms SLO 的 10 倍 → **不進 production** | v1.2.1（本機 Embedding、loopback Qdrant）—— [rerank design](docs/design/v1.2.1-rerank-design.md) |

> 歷史數值皆標明其版本與 Embedding 模型；v1.3 起 Embedding 改為外部 API，這些數值無法在目前 `main` 重現，
> 也不代表目前設定的效能（見 [docs/reports/](docs/reports/README.md)）。

---

## 文件

| 想做什麼 | 從這裡開始 |
| --- | --- |
| 部署與排除啟動問題 | [部署指南](docs/deployment.md) |
| 呼叫 API | [API Reference](docs/api-reference.md) |
| 開發、執行評估 CLI | [Developer Guide](docs/developer-guide.md) · [Testing](docs/testing.md) |
| 了解設計決策 | [Optimizer 架構](docs/design/v1.1-retrieval-optimizer-architecture.md) · [Agent 設計](docs/design/v1.2-agent-design.md) · [Rerank 設計](docs/design/v1.2.1-rerank-design.md) |
| 版本變更與歷史紀錄 | [CHANGELOG](CHANGELOG.md) · [完整文件索引](docs/README.md) |

## 已知限制

- Production 檢索為純向量（dense-only）；Cross-Encoder rerank 只存在於離線評估層，且延遲不符既有 SLO。
- 預設分數門檻 `0.55` 以 `bge-small-zh-v1.5` 校準，**未對 `bge-m3` 或其他模型重新校準**。
- 評估資料集規模小，示範推薦設定仍為 `Apply blocked`；Agent 證明的是迴圈與拒絕行為正確，而非品質改善。
- **沒有身分驗證**，不應直接暴露於公開網路。

完整清單見 [known-limitations.md](docs/known-limitations.md)。範例文件皆為作品集示範建立的**虛構資料**，不代表任何真實公司或設備。

## 授權

本專案程式碼的授權條款**尚未指定**。Repository 內的第三方資料（SciFact：以 CC BY-NC 2.0 保守標示，各發布管道標示不一致；
MOJ 全國法規資料庫：政府資料開放授權條款第 1 版）與相依套件（含 AGPL-3.0 的 PyMuPDF）適用其各自授權，
見 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
