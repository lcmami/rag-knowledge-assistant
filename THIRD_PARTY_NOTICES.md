# Third-Party Notices

本專案包含或依賴下列第三方資料與軟體。它們各自適用其原始授權，**不受本專案自身授權條款涵蓋**。

## 隨 repository 散布的第三方資料

| 路徑 | 來源 | 授權 | 備註 |
| --- | --- | --- | --- |
| `evaluation/datasets/scifact_agent/` | SciFact（Allen Institute for AI），經 BEIR 收錄版本 | **CC BY-NC 2.0**（姓名標示－非商業性），保守標示；各管道標示不一致，見[下方說明](#scifact-授權標示差異) | 僅限非商業用途；詳見該目錄的 [README](evaluation/datasets/scifact_agent/README.md) |
| `evaluation/corpora/moj-law/` | 中華民國法務部 全國法規資料庫 開放資料 | 政府資料開放授權條款－第 1 版（OGDL-Taiwan-1.0） | 須標示出處；詳見該目錄的 [README](evaluation/corpora/moj-law/README.md) |
| `sample_docs/equipment_maintenance_manual.pdf` 內嵌字型子集 | Droid Sans Fallback（由 PyMuPDF 內建 CJK 字型產生） | Apache License 2.0 | PDF 本身內容為本專案自製的虛構文件 |

`sample_docs/` 的其餘文件、`evaluation/fixtures/`、`evaluation/datasets/v1.1/` 與 `evaluation/cases.json`、
`evaluation/questions.json` 皆為本專案自行撰寫的虛構智慧製造資料。

### SciFact 授權標示差異

本專案的 SciFact 資料轉換自 **BEIR 收錄的 SciFact**（`cases-v1.json` 的 `notes`：「Converted from BEIR SciFact」）。
當時實際由哪個管道下載（BEIR 官方 zip 或 Hugging Face `BeIR/scifact`）**未留下紀錄**。各管道的授權標示如下
（2026-12-08 查證）：

| 管道 | 授權標示 |
| --- | --- |
| [allenai/scifact](https://github.com/allenai/scifact) `LICENSE.md`，2020-07-30 版（BEIR 收錄時的上游條款） | 資料集整體：CC BY-NC 2.0 |
| [allenai/scifact](https://github.com/allenai/scifact/blob/master/LICENSE.md) `LICENSE.md`，2023-09-28 起 | claims 與 evidence 標註：CC BY 4.0；corpus 摘要（取自 S2ORC）：ODC-By 1.0；程式碼：Apache-2.0 |
| BEIR（[beir-cellar/beir](https://github.com/beir-cellar/beir) README 與官方 `scifact.zip`） | 未另行標示資料授權，連結回 SciFact 首頁 |
| Hugging Face [`BeIR/scifact`](https://huggingface.co/datasets/BeIR/scifact) dataset card | `cc-by-sa-4.0` |

本專案採用其中**最嚴格**的 CC BY-NC 2.0 標示（僅限非商業用途、須標示出處）。這是保守做法，
**並非法律意見，也不代表已排除授權風險**；作商業用途或再散布前，請自行確認適用條款或移除該目錄。

## 執行期相依套件（未隨 repository 散布）

以下為 `pyproject.toml` 宣告的 Python 套件（授權取自套件 metadata）。

| 套件 | 授權 | 用途 |
| --- | --- | --- |
| fastapi | MIT | Web 框架 |
| uvicorn | BSD-3-Clause | ASGI server |
| pydantic / pydantic-settings | MIT | 資料驗證與設定 |
| python-multipart | Apache-2.0 | 檔案上傳 |
| **pymupdf** | **GNU AGPL-3.0**（或 Artifex 商業授權，雙授權） | PDF 解析 |
| qdrant-client | Apache-2.0 | 向量資料庫 client |
| openai | Apache-2.0 | OpenAI-compatible Embedding / LLM client |
| httpx | BSD-3-Clause | HTTP client |
| pytest（dev） | MIT | 測試 |
| sentence-transformers / transformers / torch（選用 `[rerank]`） | Apache-2.0 | 離線 Cross-Encoder rerank |
| @playwright/test（Node，僅 E2E 測試） | Apache-2.0 | 前端 E2E 測試 |

**PyMuPDF（AGPL-3.0）注意事項**：本專案在 `app/services/pdf_loader.py` 匯入 PyMuPDF。
散布包含 PyMuPDF 的成品（例如 Docker image），或將修改後的服務以網路方式提供他人使用時，
須遵守 AGPL-3.0 對整體作品提供原始碼的要求，或另向 Artifex 取得商業授權。

## 外部服務與模型

Qdrant（`qdrant/qdrant` Docker image，Apache-2.0）、Embedding 模型（例如經 Ollama 提供的 `bge-m3`）
與 LLM Provider 皆由使用者自行部署或連線，**不隨本 repository 散布**，其授權與使用條款由使用者自行確認。
