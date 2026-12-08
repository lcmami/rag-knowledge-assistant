# 截圖說明（v1.3.1）

> README 與文件使用的目前介面截圖。檔名前綴標示資料來源，兩類**不可混為一談**：
>
> - `real-*`：在獨立環境以**真實 Embedding（與 LLM）Provider 實際執行**的結果。
> - `demo-*`：Retrieval Optimizer 畫面，資料來自 seeder 產生的 **demo fixture**（`demo_fixture=true`，
>   畫面上方標示「Demo fixture：非真實 production run」），**不是**真實 Optimizer 搜尋或部署結果。
>
> 歷史截圖（v1.0 RAG 畫面、v1.1 Optimizer 畫面）已移至 [`history/v1.0/screenshots/`](../history/v1.0/screenshots/)
> 與 [`history/v1.1/screenshots/`](../history/v1.1/screenshots/)，不再作為首頁展示圖片。

## 檔案

| 檔案 | 類型 | 內容 |
| --- | --- | --- |
| `real-01-documents.png` | 真實執行（未設定 LLM） | 上傳 `sample_docs/` 5 份文件後的文件清單（皆 `indexed`） |
| `real-02-retrieval-e102.png` | 真實執行（未設定 LLM） | 向量檢索「設備出現 E102 警報時，應該如何處理？」，命中 5 筆，最高 score 0.7423 |
| `real-03-retrieval-unrelated.png` | 真實執行（未設定 LLM） | 無關問題「公司員工餐廳今天的午餐菜單是什麼？」，0 筆通過 threshold |
| `real-04-rag-e102.png` | 真實執行（LLM） | RAG 問答同一 E102 問題，回答附 `[S1]`、`[S2]`、`[S5]` 引用 |
| `real-05-rag-not-in-docs.png` | 真實執行（LLM） | 文件中不存在的事實「E102 感測器通訊異常的原廠保固期是多久？」→ 系統拒答（來源為空） |
| `demo-01-optimizer-overview.png` | demo fixture | Optimizer Overview：資料集覆蓋、搜尋狀態、Apply 資格 |
| `demo-02-search-results.png` | demo fixture | Search Results：Known limitations 與候選設定表 |
| `demo-03-human-review.png` | demo fixture | Human Review：審核工作階段與統計 |
| `demo-04-deployment-blocked.png` | demo fixture | Deployment：Admin write 停用、alias 狀態、Apply blocked 與原因 |

所有截圖：Chromium（Playwright）、視窗 **1280 × 800**（16:10）、`deviceScaleFactor` 1，只擷取可視範圍。

## 擷取環境（2026-12-08）

| 項目 | 設定 |
| --- | --- |
| 程式 | `git archive` 匯出 `docs/readme-redesign` 分支（commit `d7aa689`，產品程式碼與 v1.3.1 tag 相同）至暫存目錄；副本內**沒有 `.env`** |
| API | 開發機 venv（Python 3.14）`uvicorn app.main:app`，`127.0.0.1:8098` |
| Qdrant | 臨時容器 `qdrant/qdrant:v1.20.3`（`--rm`、無 volume、主機埠 6343），collection `readme_shots` |
| Metadata／上傳 | 暫存目錄內的 SQLite 與 upload 目錄 |
| Embedding | 本機 Ollama 0.40.16 `bge-m3`（1024 維、無 query instruction），threshold 為預設 `0.55` |
| LLM（僅 `real-04`、`real-05`，以及 `demo-*` 的頁首狀態） | Groq `openai/gpt-oss-20b`、`LLM_MAX_TOKENS=4000` |
| Optimizer 資料（`demo-*`） | `python -m scripts.seed_optimizer_ui_demo` 產生於暫存目錄的 fixture，三個 read-only 路徑指向該處 |

說明：

- 所有設定以 **process 環境變數**提供；開發機 `.env` 未修改，既有 Docker volume、`storage/`、`evaluation/demo/` 皆未使用。
  擷取完成後暫存 Qdrant 容器已移除。
- 開發機 `.env` 的 `LLM_MODEL=llama-3.3-70b-versatile` 已自 Groq 模型清單下架（2026-12-08 再次確認），
  因此只在擷取用的 process 內覆寫為 v1.3.0／v1.3.1 驗收通過的 `openai/gpt-oss-20b`。
  `LLM_MAX_TOKENS=4000` 沿用 [v1.3.1 驗收](../history/v1.3/acceptance-v1.3.1.md#8-自-v130-升級驗證)的調整（此 reasoning model 在 1000 時可能於思考階段用完 token 預算）。
- `real-01`～`real-03` 在**未設定 LLM** 時擷取，因此頁首顯示「LLM 未設定」提示；`real-04`、`real-05` 為同一份資料重新以 LLM 設定啟動後擷取。
- `real-*` 的分數、延遲與回答文字為該次執行的實際輸出，僅作畫面示範，**不是**效能或品質評估結果；
  LLM 回答在不同次執行間可能不同。`0.55` threshold 未針對 `bge-m3` 重新校準（見 [known-limitations](../known-limitations.md)）。

## 重現

以 [`scripts/capture_readme_screenshots.mjs`](../../scripts/capture_readme_screenshots.mjs) 操作已啟動的服務（腳本本身不啟動 API）：

```bash
# 1. 依上表啟動獨立環境的 API（未設定 LLM），再上傳 sample_docs 並擷取 real-01～03
SHOT_BASE_URL=http://127.0.0.1:8098 node scripts/capture_readme_screenshots.mjs retrieval
# 2. 以相同資料、加上 LLM 設定重新啟動 API，擷取 real-04～05（會呼叫 LLM Provider）
SHOT_BASE_URL=http://127.0.0.1:8098 node scripts/capture_readme_screenshots.mjs rag
# 3. 加上三個 OPTIMIZER_*_DB_PATH 指向 seeder fixture 後重新啟動 API，擷取 demo-01～04
SHOT_BASE_URL=http://127.0.0.1:8098 node scripts/capture_readme_screenshots.mjs demo
```

`retrieval` 模式會上傳 `sample_docs/` 的全部檔案，請只對空的獨立環境執行。
