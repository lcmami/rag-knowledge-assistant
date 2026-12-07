# MOJ 全國法規資料庫 Snapshot（第三方開放資料）

本目錄的 `*/normalized/` 與 `*/manifest.json` 由法務部**全國法規資料庫**開放資料
（中文法規法律資料檔，`https://law.moj.gov.tw/api/Ch/Law/JSON`）經本專案的
`evaluation/corpus` pipeline 擷取、篩選與正規化而成；原始 ZIP / JSON（`*/raw/`）未納入版控，
其 SHA-256 記錄在各 snapshot 的 `manifest.json`。

## 授權與出處標示

- 資料提供機關：中華民國法務部（全國法規資料庫）
- 授權條款：**政府資料開放授權條款－第 1 版**（Open Government Data License, version 1.0，OGDL-Taiwan-1.0）
  <https://data.gov.tw/license>
- 該條款允許不限目的、非專屬、免授權金地重製、改作與散布，惟須標示出處；
  依條款，以創用 CC「姓名標示 4.0 國際版」方式利用亦視為符合。
- 法律條文本身依著作權法第 9 條不得為著作權之標的；上述標示針對資料庫提供的開放資料。

## 本專案所做的修改

- 依 snapshot 的 `selection`（例如前 100 部、依 pcode 排序；challenge snapshot 另納入易混淆法規）篩選法規。
- 正規化為每部法規一個 Markdown 檔；處理方式見
  [docs/design/corpus-moj-law-ingestion.md](../../../docs/design/corpus-moj-law-ingestion.md)。

## Snapshots

| Snapshot | 用途 |
| --- | --- |
| `moj-chlaw-20260821-2e815ced-9629909b` | Slice D pilot（pcode-first） |
| `moj-chlaw-20260821-60e8123b-9629909b` | Slice D2 challenge corpus |

只供離線評估使用，不被正式 API 讀取。
