# Factory RAG Assistant v1.3.1 Release Notes

發布日期：2026-12-08

v1.3.1 是 v1.3.0 的修正版：修復部署與執行期缺陷、補上 CI，並整理文件結構。
**沒有新增產品功能**，也沒有重新量測或重新校準任何模型。完整清單見 [CHANGELOG](../../../CHANGELOG.md)。

## 重點修正

- **`failed` 文件可直接重新上傳**：修正原因（例如補上 Embedding 設定）後重新上傳同一檔案，
  會沿用原 `document_id` 重新索引並回 `201`，不會產生重複的 chunk、向量或資料庫記錄。
  `indexing` / `indexed` 的重複上傳仍回 `409`。
- **Optimizer 作用中子分頁不再顯示為空白藍色方塊**。
- **`.env.example` 可直接使用**：空白的 `EMBEDDING_DIMENSION=` 不再讓 API 無法啟動。
- **`deploy.sh` 失敗時不再顯示成功**：檢查 `.env`、等待 `/health`、檢查 `/ready`，並實際呼叫一次 Embedding。
- **超過 Embedding 上限的問題回 `422`**（原為 `500`）。
- **Docker image 由約 1.3 GB 降為約 0.8 GB**；Qdrant 固定為 `qdrant/qdrant:v1.20.3`；
  Linux Docker Engine 可經 `host.docker.internal` 連到主機上的 Embedding 服務。
- **GitHub Actions CI**：Python 3.11–3.13 單元測試、Playwright E2E、Docker build 與啟動 smoke test。

## 自 v1.3.0 升級

```bash
git pull
bash deploy.sh        # 或 docker compose up -d --build
```

- 既有 `app_storage`、`qdrant_data` volume 沿用即可，**不需要重新 indexing**。
  已以獨立環境實際驗證：v1.3.0 建立的文件、向量、檢索與 RAG 查詢在升級後不變，新文件上傳正常
  （[驗收紀錄](acceptance-v1.3.1.md#8-自-v130-升級驗證)）。
- `.env` 不需修改。
- 若先前的 `qdrant:latest` 版本高於 v1.20.3，請先把 compose 的 Qdrant image 調整為原版本，避免降版。
- 不再使用的 `hf_cache` volume 不會被自動刪除，可自行移除。
- 離線評估的 embedding fingerprint 已變更：v1.3.0 以前的評估 cache 不再命中（Qdrant 正式向量不受影響）。

詳見 [deployment.md §6](../../deployment.md#6-自-v130-升級)。

## 授權提醒

本專案尚未選定授權（repository 沒有 LICENSE）。PDF 解析使用 PyMuPDF（AGPL-3.0 / 商業雙授權），
評估資料含第三方 SciFact 與法務部法規資料，各自適用其原始授權，見 [THIRD_PARTY_NOTICES](../../../THIRD_PARTY_NOTICES.md)。
SciFact 在不同發布管道的授權標示不一致（CC BY-NC 2.0／CC BY 4.0 + ODC-By 1.0／CC BY-SA 4.0），
本專案以最嚴格的 CC BY-NC 2.0 保守標示並記錄差異，**不代表已排除授權風險**。

## 已知限制

見 [known-limitations.md](../../known-limitations.md)。
