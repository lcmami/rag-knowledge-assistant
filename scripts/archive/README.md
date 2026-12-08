# 已封存的歷史腳本

此目錄保存**特定版本的一次性驗證／量測工具**。它們留作歷史證據的產生方式紀錄，
不屬於目前的開發、測試或部署流程，也不會被複製進 Docker image（見 `.dockerignore`）。

v1.3.1 封存時只調整了 repo 根目錄的推導（多往上三層）與輸出位置，**未修改量測邏輯**。
這些腳本不在 CI 中執行，也不保證在目前的 Embedding API 架構下可重現當時的數值；
各版本的原始結果請見 [docs/reports/](../../docs/reports/README.md)。

| 腳本 | 版本 | 用途 | 現況 |
| --- | --- | --- | --- |
| [v1.0/verify_slice.py](v1.0/verify_slice.py) | v1.0 | Vertical slice／重啟後持久化檢查 | 已由 `tests/integration/` 取代 |
| [v1.0/verify_lifecycle.py](v1.0/verify_lifecycle.py) | v1.0 | 文件生命週期 14 項手動檢查 | 已固化為 `tests/integration/test_lifecycle.py` |
| [v1.0/verify_rag.py](v1.0/verify_rag.py) | v1.0 | RAG 問答（fake / 真實 LLM）手動檢查 | 已由 `test_rag_integration.py`、`test_rag_llm_smoke.py` 取代 |
| [v1.0/demo_frontend.py](v1.0/demo_frontend.py) | v1.0 | 有頭 Playwright demo 錄影與截圖（產生現位於 `docs/history/v1.0/screenshots/` 的 01–07） | 需另裝 Python `playwright`；v1.3.1 起輸出改至 gitignored 的 `evaluation/runs/demo-run/`，不再覆寫歷史截圖 |
| [v1.2.1/derive_rerank_latency_budget.py](v1.2.1/derive_rerank_latency_budget.py) | v1.2.1 | Rerank R0 prerequisite gates 與 provisional latency budget | 需 `pip install ".[rerank]"`；v1.3 起 dense 端走 Embedding API，數值不可與 v1.2.1 報告比較 |
| [v1.2.1/measure_rerank_end_to_end_latency.py](v1.2.1/measure_rerank_end_to_end_latency.py) | v1.2.1 | Rerank R2 end-to-end latency 實測 | 同上 |

執行方式（以 repo 根目錄為工作目錄）：

```bash
python scripts/archive/v1.0/verify_rag.py
```
