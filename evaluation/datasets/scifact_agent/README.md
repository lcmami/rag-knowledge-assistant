# SciFact Agent Dataset（第三方資料）

本目錄的內容**不是**本專案原創，授權也**不同於**本專案程式碼。

## 來源

- **SciFact**（Allen Institute for AI）：Wadden et al., *Fact or Fiction: Verifying Scientific Claims*,
  EMNLP 2020。原始資料：<https://github.com/allenai/scifact>
- 本目錄使用的是 **BEIR** 基準所收錄的 SciFact 版本（Thakur et al., *BEIR: A Heterogeneous Benchmark for
  Zero-shot Evaluation of Information Retrieval Models*, NeurIPS 2021 Datasets and Benchmarks）。

## 授權

本目錄以 **Creative Commons Attribution-NonCommercial 2.0（CC BY-NC 2.0）** 標示：
可在**非商業用途**下重製與改作，但必須標示來源。

SciFact 在不同發布管道的授權標示並不一致（2026-12-08 查證）：

- allenai/scifact 2020-07-30 版 `LICENSE.md`（BEIR 收錄時的條款）：資料集整體 CC BY-NC 2.0。
- allenai/scifact 2023-09-28 起的 `LICENSE.md`：claims 與 evidence 標註 CC BY 4.0；corpus 摘要（S2ORC）ODC-By 1.0。
- BEIR README 與官方 `scifact.zip`：未另行標示資料授權。
- Hugging Face `BeIR/scifact` dataset card：`cc-by-sa-4.0`。

本目錄轉換自 BEIR 版本，但當時實際下載管道未留下紀錄，因此採用最嚴格的 CC BY-NC 2.0 作為保守標示。
這不是法律意見，**也不代表已排除授權風險**。比較表見 [THIRD_PARTY_NOTICES](../../../THIRD_PARTY_NOTICES.md#scifact-授權標示差異)。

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
