# Factory RAG 知識助理

[![CI](https://github.com/lcmami/rag-knowledge-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/lcmami/rag-knowledge-assistant/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![Version](https://img.shields.io/badge/version-1.3.1-informational)
![Deploy](https://img.shields.io/badge/deploy-Docker%20Compose-2496ED)

**可自架的智慧製造文件 RAG 知識助理，附有人工把關的檢索評估與最佳化工作流程。**

上傳設備手冊、SOP 與規格文件，即可得到**附引用來源、找不到就拒答**的回答；
當檢索品質需要調整時，用**人工審核過的評估資料集**與**受約束的 LLM Agent** 找出更好的設定，
並在人工確認後才切換上線。Embedding 與 LLM 皆使用 OpenAI-compatible 端點，不綁定特定供應商。

> **English summary** — A self-hostable RAG assistant for manufacturing documents (FastAPI · Qdrant ·
> any OpenAI-compatible embedding/LLM). Answers carry validated citations and refuse when evidence is
> missing. A built-in Retrieval Optimizer evaluates chunking/retrieval settings against a human-reviewed
> dataset; a bounded LLM agent may *propose* changes, but only a deterministic gate decides whether a
> proposal wins, and only a human can deploy it. All sample data is fictional.

<p align="center">
  <img src="docs/screenshots/v1.0/08-real-rag-e102.png" alt="RAG 問答：回答 E102 警報處理方式，並附 [S1] [S2] 引用來源與分數" width="49%" />
  <img src="docs/screenshots/v1.1/search-comparison.png" alt="Retrieval Optimizer：候選設定、指標比較與逐題 Top-5 差異" width="49%" />
</p>

---

## 解決什麼問題

讓 RAG「能動」不難；難的是讓它**可信**，並且知道**改了設定之後到底有沒有變好**。

| 常見做法的痛點 | 本專案的做法 |
| --- | --- |
| LLM 回答看似合理，但引用的段落不存在或對不上 | 來源由後端依檢索結果組裝，LLM 引用無效來源時 **fail-closed** |
| 文件裡沒有的事，模型照樣編一個答案 | **雙層拒答**：分數未達門檻直接拒答、不呼叫 LLM；通過後再由 LLM 判斷證據是否足以回答 |
| Chunking、Top-K、Threshold 靠感覺調整 | 以**版本化評估資料集**（tune／validation／test）在隔離環境比較候選設定 |
| 評估題目由 LLM 大量生成，品質無人把關 | LLM 只產生**候選題目**，逐題經人工審核、綁定文件證據後才進入正式資料集 |
| 讓 AI Agent 自己調參、自己宣布成功 | **LLM 只提案，不裁判**：提案先過嚴格驗證，勝負由 deterministic gate 判定；候選被拒絕是有效結果 |
| 新設定直接覆蓋線上索引，出事難以回復 | 新設定建在獨立 collection，人工確認後以 **Qdrant alias 原子切換**，可 rollback |

---

## 核心功能

### 知識問答

- **文件管理**：上傳 Markdown／TXT／PDF，SHA-256 去重，依標題結構切分並建立向量索引；索引失敗的文件可直接重新上傳重試。
- **向量檢索**：Top-K + 分數門檻過濾；不需 LLM 即可使用，適合先確認「找不找得到」。
- **RAG 問答**：回答附 `[S1]`、`[S2]` 引用與原文段落；引用驗證與雙層拒答如上表。
- **健康檢查**：`/health`、`/ready` 分項回報 Qdrant、collection、Embedding 設定、metadata DB 與 LLM 設定狀態。

### Retrieval Optimizer（檢索最佳化）

- **人工審核的評估資料集**：LLM 協助出題 → 人工逐題接受／修改／拒絕並綁定證據 → 發布為版本化資料集；
  涵蓋可回答、不可回答、易混淆等題型，並提示覆蓋缺口。
- **隔離試驗與候選比較**：每組 chunking／retrieval 設定在獨立的 `optimizer_` collection 執行，
  計算 Recall@K、MRR、nDCG、不可回答誤答率、延遲等指標，以 Hard Constraints 與 Pareto 篩選。
- **受控部署**：Apply 需同時符合資格條件，並輸入完整確認字串（typed confirmation）；
  Admin 寫入預設停用，所有操作寫入 append-only audit，支援 rollback。
- **唯讀管理介面**：前端第四個分頁呈現 Overview、Search Results、Human Review、Deployment；
  長時間搜尋只在 CLI 執行，不影響線上問答。

### Retrieval Optimization Agent（LLM 輔助最佳化）

- **有界迴圈**：回合數、LLM 呼叫次數、連續被拒次數皆有硬性上限。
- **受控 Context**：LLM 只看得到 tune 的逐題失敗與指定文件片段；validation 只給 `pass／fail`，test 完全隱藏。
- **嚴格驗證**：提案必須是合法 JSON、只能改白名單參數、數值在界限內、變更數有上限、不得重複，
  探針問題的錨點文字必須真的出現在所引用的段落中。
- **不自動上線**：Agent 不 Apply、不發布資料集、不碰正式 collection。

---

## Retrieval Optimizer 與 Agent 工作流程

### 從文件到上線：人工把關的最佳化閉環

```mermaid
flowchart LR
    DOC[文件語料] --> GEN[LLM 產生<br/>候選題目]
    GEN --> REVIEW{人工審核<br/>接受 · 修改 · 拒絕<br/>綁定文件證據}
    REVIEW -->|發布| DS[(版本化資料集<br/>tune · validation · test)]
    DS --> TRIAL[隔離試驗<br/>候選 chunking / retrieval 設定]
    TRIAL --> SELECT[Hard Constraints<br/>+ Pareto 篩選]
    SELECT --> ELIG{Apply 資格檢查}
    ELIG -->|不符合| BLOCK[Apply blocked<br/>列出原因]
    ELIG -->|符合| HUMAN{人工確認<br/>typed confirmation}
    HUMAN --> ALIAS[Qdrant alias<br/>原子切換]
    ALIAS -. 可 rollback .-> ALIAS
```

### Agent：LLM 只提案，不裁判

```mermaid
flowchart TB
    subgraph LLM["LLM：提出假設"]
        CTX[受控 Context<br/>tune 失敗案例 · 文件片段 · 上一輪探針比較] --> PROP[診斷 + 設定提案<br/>+ 探針問題]
    end

    subgraph GATE["程式判定：決定是否勝出"]
        PARSE[嚴格 JSON 解析<br/>fail-closed] --> VAL[Validator<br/>白名單 · 界限 · 變更數 · 去重 · 錨點驗證]
        VAL -->|不合法| REJ1[記錄拒絕<br/>不執行試驗]
        VAL -->|合法| TRIAL[隔離 Candidate Trial]
        TRIAL --> PROBE[Parent / Candidate<br/>探針比較]
        PROBE --> HC[Validation<br/>Hard Constraints]
        HC --> CMP[Deterministic Comparator]
        CMP -->|勝出| PROMO[成為下一輪 Parent]
        CMP -->|未勝出| KEEP[保留原 Parent<br/>清理 Candidate]
    end

    DS[(人工審核資料集)] --> TRIAL
    DS --> HC
    PROP --> PARSE
    PROMO -. 下一輪 .-> CTX
    KEEP -. 下一輪或停止 .-> CTX
```

- 若品質指標完全打平、只能靠 config hash 排序，判定為**未勝出**——hash 只用來讓排序可重現，不是品質指標。
- 迴圈結束後 Recommendation 維持 `not_evaluated`，不會觸發任何 Apply；是否上線仍走上一張圖的人工流程。

設計細節：[Optimizer 需求](docs/design/v1.1-retrieval-optimizer-requirements.md) ·
[Optimizer 架構](docs/design/v1.1-retrieval-optimizer-architecture.md) ·
[Agent 設計](docs/design/v1.2-agent-design.md)

---

## 產品介面

| | |
| :---: | :---: |
| <img src="docs/screenshots/v1.0/08-real-rag-e102.png" alt="RAG 問答畫面" width="100%" /> | <img src="docs/screenshots/v1.0/05-retrieval-no-result.png" alt="向量檢索：無關問題未通過門檻" width="100%" /> |
| **RAG 問答**：回答附引用編號，下方列出原文段落與分數 | **第一層拒答**：無關問題沒有結果通過門檻，不呼叫 LLM |
| <img src="docs/screenshots/v1.1/human-review.png" alt="Human Review：審核工作階段與題目狀態" width="100%" /> | <img src="docs/screenshots/v1.1/deployment-blocked.png" alt="Deployment：Apply blocked 與資格原因" width="100%" /> |
| **Human Review**：題目逐筆接受／拒絕，標示題型與證據數 | **Deployment**：資格不符時 Apply blocked，並列出原因 |

<details>
<summary>Optimizer Overview 與 Search Results 完整畫面</summary>

<img src="docs/screenshots/v1.1/optimizer-overview.png" alt="Optimizer Overview：資料集覆蓋、搜尋狀態與 Apply 資格" width="80%" />

<img src="docs/screenshots/v1.1/search-comparison.png" alt="Search Results：候選表、指標比較與逐題 Top-5 差異" width="80%" />

</details>

> 截圖說明：上排為 v1.0 介面以真實 Embedding 與 LLM Provider 執行的畫面（當時尚無第四個分頁）；
> 下排與摺疊區為 v1.3.1 重新擷取的 Optimizer 管理介面，資料為 **demo fixture**（畫面上已標示），非真實 production run。

---

## Quick Start

**需求**：Docker（含 Compose v2）與一個 OpenAI-compatible **Embedding API**。最簡單的本機選擇是
[Ollama](https://ollama.com/)：`ollama pull bge-m3`。LLM 為選填，未設定時文件管理與檢索仍可使用。

**1. 設定 `.env`**

```bash
cp .env.example .env
```

至少填入 Embedding 設定（以本機 Ollama 為例）：

```dotenv
EMBEDDING_BASE_URL=http://host.docker.internal:11434/v1
EMBEDDING_API_KEY=ollama
EMBEDDING_DIMENSION=1024
# 選填：啟用 RAG 問答
# LLM_BASE_URL=...  LLM_API_KEY=...  LLM_MODEL=...
```

**2. 啟動**

```bash
bash deploy.sh
```

腳本會檢查設定、建置並啟動服務，確認 `/ready` 與 Embedding 端點皆可用後才顯示「部署完成」。
（Windows 請在 Git Bash 執行。）

**3. 開始使用**

開啟 <http://localhost:8000/>，在「文件管理」上傳 [`sample_docs/`](sample_docs/) 中的範例文件，
再到「RAG 問答」輸入：`設備出現 E102 警報代表什麼？`

API 文件位於 <http://localhost:8000/docs>。不使用 `deploy.sh` 的方式、本機開發環境、啟動錯誤排除、
Windows 注意事項與版本升級，請見 **[部署指南](docs/deployment.md)**。

---

## 系統架構

```mermaid
flowchart LR
    subgraph UI["前端（Vanilla JS）"]
        T1[文件管理]
        T2[向量檢索]
        T3[RAG 問答]
        T4[Retrieval Optimizer<br/>唯讀報表 · 受控部署]
    end

    subgraph API["FastAPI"]
        DOCS["/api/documents"]
        RET["/api/retrieve"]
        QRY["/api/query"]
        OPT["/api/optimizer/*"]
    end

    subgraph SVC["核心服務"]
        ING[解析 · 切分 · 索引]
        SEARCH[檢索 + 門檻過濾]
        RAG[雙層拒答<br/>Citation 驗證]
    end

    subgraph OFF["離線評估（CLI）"]
        REV[Review CLI<br/>人工審核出題]
        SRCH[Optimizer Search]
        AGT[Optimization Agent]
    end

    subgraph EXT["外部端點（OpenAI-compatible）"]
        EMB[Embedding API]
        LLM[LLM API]
    end

    subgraph DATA["儲存"]
        QD[(Qdrant<br/>collection + alias)]
        SQL[(SQLite<br/>文件 · 審核 · 搜尋 · 部署紀錄)]
        FS[(上傳檔案)]
    end

    T1 --> DOCS --> ING
    T2 --> RET --> SEARCH
    T3 --> QRY --> RAG --> SEARCH
    T4 --> OPT
    ING --> EMB
    SEARCH --> EMB
    RAG --> LLM
    ING --> QD & SQL & FS
    SEARCH --> QD
    OPT --> SQL
    OPT -. 人工確認後切換 .-> QD
    REV & SRCH & AGT --> SQL
    SRCH & AGT -. 隔離 optimizer_ collection .-> QD
    REV & AGT --> LLM
```

| 層面 | 技術 |
| --- | --- |
| API | Python 3.11+ · FastAPI · Uvicorn |
| 前端 | HTML · CSS · Vanilla JavaScript（無框架、無建置步驟） |
| Embedding / LLM | OpenAI Python SDK，指向任何 OpenAI-compatible 端點（已驗證：Ollama `bge-m3`、Groq） |
| 向量資料庫 | Qdrant `v1.20.3`（Cosine、collection alias） |
| Metadata | SQLite |
| 文件解析 | PyMuPDF（PDF）、Markdown／純文字 |
| 測試與 CI | pytest · Playwright · GitHub Actions（Python 3.11／3.12／3.13 · E2E · Docker build） |
| 部署 | Docker Compose（API + Qdrant + 持久化 volume）· `deploy.sh` |

API 端點與錯誤碼見 [API Reference](docs/api-reference.md)；專案結構、環境變數與評估 CLI 見
[Developer Guide](docs/developer-guide.md)。

---

## 實驗成果與工程驗收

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
- 管理介面定位為單機本地使用，**沒有身分驗證**，不應直接暴露於公開網路。

完整清單見 [known-limitations.md](docs/known-limitations.md)。範例文件皆為作品集示範建立的**虛構資料**，
不代表任何真實公司或設備。

## 授權

本專案程式碼的授權條款**尚未指定**。Repository 內的第三方資料（SciFact：以 CC BY-NC 2.0 保守標示，各發布管道標示不一致；
MOJ 全國法規資料庫：政府資料開放授權條款第 1 版）與相依套件（含 AGPL-3.0 的 PyMuPDF）適用其各自授權，
見 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
