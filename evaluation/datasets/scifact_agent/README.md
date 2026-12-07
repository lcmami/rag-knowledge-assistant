# SciFact Agent Dataset（第三方資料）

本目錄的內容**不是**本專案原創，授權也**不同於**本專案程式碼。

## 來源

- **SciFact**（Allen Institute for AI）：Wadden et al., *Fact or Fiction: Verifying Scientific Claims*,
  EMNLP 2020。原始資料：<https://github.com/allenai/scifact>
- 本目錄使用的是 **BEIR** 基準所收錄的 SciFact 版本（Thakur et al., *BEIR: A Heterogeneous Benchmark for
  Zero-shot Evaluation of Information Retrieval Models*, NeurIPS 2021 Datasets and Benchmarks）。

## 授權

SciFact 資料以 **Creative Commons Attribution-NonCommercial 2.0（CC BY-NC 2.0）** 釋出：
可在**非商業用途**下重製與改作，但必須標示來源。

- 授權條款：<https://creativecommons.org/licenses/by-nc/2.0/>
- 本專案未來若對程式碼採用其他授權（例如 MIT），**不適用於本目錄**；本目錄內容仍受 CC BY-NC 2.0 約束。
- 若要將本專案用於商業用途，請移除本目錄或另行取得授權。

## 本專案所做的修改

依 [cases-v1.json](cases-v1.json) 的 `notes` 欄位與 [split_manifest.json](split_manifest.json)：

- `corpus/`：每篇 SciFact 摘要轉存為一個 Markdown 檔（`scifact_<doc_id>.md`，標題 + 摘要），
  全部保留作為檢索干擾項。
- `cases-v1.json`：轉換為本專案的 v1.1 evaluation case schema；原 train queries 以 random seed 42
  決定性地 80/20 切分為 tune / validation，原 BEIR test 保留為 test。BEIR qrels 為文件層級相關性，
  因此 `expected_evidence` 涵蓋整份相關文件。

## 用途

只供離線評估使用（`evaluation/configs/v12-agent-scifact.json`、`v11-search-scifact-chunking.json`）；
不被正式 API 讀取，也不參與單元測試。
