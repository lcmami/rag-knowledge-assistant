# 已知限制

> 依版本整理（v1.3.1 自 README 移出並更新）。編號沿用 v1.3.0 README，新增項目接續編號。
> 所有結果僅適用於受版控的示範語料，不代表已找到全域最佳參數，也尚未經過生產環境驗證。
> 範例文件皆為作品集示範建立的**虛構資料**，不代表任何真實公司或設備。

## v1.0 RAG

1. Production retrieval 是純向量 baseline（未加入 keyword / hybrid / reranker）。離線 evaluation 層自 v1.2.1
   起具備 Cross-Encoder reranking，但 production `/api/retrieve` 維持 dense-only（見
   [v1.2.1 rerank design](design/v1.2.1-rerank-design.md)）。
2. 語意相近但代碼不同的警報文件，可能干擾精確代碼查詢的排序。
3. v1.0 驗證時 CX-500 查詢在第一層即被擋下；第二層語意拒答已於 v1.3.0 以外部 Provider 實際走過
   （見 [v1.3.0 驗收](history/v1.3/runtime-verification-v1.3.0.md)）。
4. 不處理在回答內容中輸出 `<think>` 的 reasoning model。v1.0 驗證模型 `llama-3.3-70b-versatile` 已自 Groq 下架；
   v1.3.0 驗證模型為 `openai/gpt-oss-20b`（推理內容由 Provider 放在獨立欄位）。

## v1.1 Retrieval Optimizer

5. 評估資料集規模較小，validation 仍缺少 identifier-bearing unanswerable case。
6. 示範資料產生的推薦設定**尚未符合套用條件**，Deployment 頁面維持 `Apply blocked`：8 個可行候選在品質指標上
   完全相同，推薦實際上由單次 latency 差異決定；`eval-e102-001` 的 first relevant rank 在 baseline 與推薦設定中皆為 2。
7. P95 latency 受單機環境與執行順序影響，hard constraint 低於本機量測雜訊底限。
8. 尚未提供 RBAC、多人審核或背景工作佇列；未實作 BM25、sparse／hybrid 或完整 active sampling。
9. 管理介面定位為 single-machine local admin，**沒有身分驗證**，不建議直接暴露至公開網路。

## v1.2 Agent

10. Demo baseline 在示範資料上 Accuracy／MRR 已是 1.0，因此迴圈證明的是「**迴圈與拒絕行為正確**」，而非品質改善。
11. 只能提出既有 whitelist 內的 chunking／retrieval 參數；Recommendation Eligibility 維持 `not_evaluated`。
12. 只有最小 Audit（完整 resume 與報表 UI 為 deferred）；單一 provider／model 的一次執行不足以證明跨模型穩健性；
    token usage 可能為 null。

## v1.2.1 Cross-Encoder Rerank（離線評估層）

13. 僅存在於離線 evaluation／optimizer 層；production `/api/retrieve` 未使用 reranker。
14. 品質改善**尚未正式成立**：tune／validation split 已飽和，而顯示改善的 test split 已於 R0.5 被檢視，
    不再是 blind holdout。結論為「訊號有前景，但未經證實」。
15. 在既有 86 ms SLO 下不具 production latency 可行性：v1.2.1 實測 `p95_retrieval_latency_ms` 為 866.47 ms
    （`dense+CE`，n=30、cache 停用、local native-Qdrant loopback、本機 Embedding），約 10.08×。
16. 未評估任何最佳化路徑（ONNX／OpenVINO／量化／換模型／GPU）。

## v1.3 Embedding API

17. `count_tokens` 以字元數估算（`len(text)`），**不是**模型 tokenizer 的 token 數。影響：
    - 文件 chunk 會被硬切到 `EMBEDDING_MAX_TOKENS`（預設 480）字元以內，因此 `CHUNK_SIZE_CHARS=600` 實際上不會達到；
    - 查詢以「query instruction + 問題」計算，超過上限時 v1.3.1 起回 `422`（v1.3.0 為 `500 EMBEDDING_ERROR`）。
18. Embedding 需外部 API 可連線；API 不可用時文件 indexing、`/api/retrieve`、`/api/query` 會回 `EMBEDDING_ERROR`。
19. v1.0–v1.2.1 的 baseline 與報告以本機 `bge-small-zh-v1.5` 量測，改用其他 Embedding 模型後數值不可直接比較。
20. `/ready` 的 `embedding` 檢查只驗證設定是否完整，**不會**在每次 probe 實際呼叫 Embedding API。
    （`deploy.sh` 另以一次 `/api/retrieve` 確認端點可連線。）
21. 直接開啟 `/static/index.html` 時前端資源會 404；請由 `/` 開啟。
22. `RETRIEVAL_SCORE_THRESHOLD=0.55` 是以 `bge-small-zh-v1.5` 校準的值，**未對 `bge-m3` 重新校準**。

## v1.3.1 整理時確認、尚未處理

23. `MAX_UPLOAD_SIZE_MB` 未被任何程式碼使用，上傳大小**沒有**限制；`HOST`／`PORT` 設定同樣未被讀取
    （本機 `uvicorn` 預設 127.0.0.1:8000，Docker 固定 0.0.0.0:8000）。兩者均保留於 Settings 以維持相容，
    已自 `.env.example` 移除以免誤導。
24. Python 相依套件未鎖定版本（`pyproject.toml` 只列名稱），不同時間建置的 image 可能取得不同版本。
25. v1.3.1 修正 Embedding Fingerprint 後，v1.3.0 以前建立的 embedding cache 不再命中（保留但不使用），
    事先記錄的 `expected_embedding_fingerprint_hash` 需重新取得。
26. 整合測試、LLM smoke 與真實 Provider 驗收需本機服務，**不在 CI 執行**；CI 只涵蓋 unit、E2E（mock API）與 Docker build。
27. ~~索引失敗的 `failed` 文件仍參與 SHA-256 重複檢查，重新上傳同一檔案會回 `409`。~~
    **v1.3.1 已修正**：`failed` 文件可直接重新上傳，沿用原 `document_id` 安全重試（見 [API Reference](api-reference.md)）。
28. Windows 原生 `curl.exe` 會把命令列參數中的中文轉為系統碼頁（非 UTF-8），以 `-d '{"question":"中文"}'` 呼叫 API
    會得到 `400`。請改用前端、Swagger UI（`/docs`）或由 stdin / 檔案傳送 UTF-8 body（見 [deployment.md §7](deployment.md#7-windows-注意事項)）。
29. ~~Optimizer 作用中的子分頁在滑鼠停留時顯示為空白藍色方塊。~~
    **v1.3.1 已修正**：全域 `button:hover` 的藍底不再套用到分頁按鈕；截圖已重新產生。

## v1.3.1 發布前確認、列入後續改善

30. 同一檔案**同時**首次上傳兩次時，第二個請求會在 SQLite `file_hash` UNIQUE constraint 失敗，回 `500` 而非 `409`
    （依程式碼判讀，未實測；v1.0 起的行為，不會產生重複記錄或向量）。
31. 索引過程中服務中斷，記錄會停在 `indexing`；此狀態的重複上傳仍回 `409`，須先 `DELETE` 該筆再上傳
    （v1.3.1 的安全重試只涵蓋 `failed`）。
32. Reasoning 型 LLM（例如 Ollama `qwen3.5`）在 `LLM_MAX_TOKENS` 偏低時，token 會在思考階段用完，
    `/api/query` 回 `LLM_EMPTY_RESPONSE`；需調高上限或使用非 reasoning 模型。
33. 自高於 v1.20.3 的 `qdrant:latest` 降版的升級情境未實測（見 [deployment.md §6](deployment.md#6-自-v130-升級)）。
34. 授權尚未定案：repository 沒有 LICENSE；PDF 解析依賴 PyMuPDF（AGPL-3.0 / 商業雙授權）；
    SciFact 各發布管道的授權標示不一致（CC BY-NC 2.0／CC BY 4.0 + ODC-By 1.0／CC BY-SA 4.0），
    本專案以最嚴格的 CC BY-NC 2.0 保守標示並記錄差異（見 [THIRD_PARTY_NOTICES](../THIRD_PARTY_NOTICES.md#scifact-授權標示差異)），
    未排除授權風險。
35. `evaluation/v11/rerank_fingerprint.py` 讀取 sentence-transformers 已棄用的 `max_length` 屬性（DeprecationWarning）。
