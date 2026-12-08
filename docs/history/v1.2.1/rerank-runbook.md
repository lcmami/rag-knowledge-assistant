# v1.2.1 Cross-Encoder Rerank — Operational Runbook

> **已凍結的歷史文件（v1.2.1）**：本 runbook 是 v1.2.1 開發期間的 session 交接手冊，內容停留在 v1.2.1 結案時
> （其中「目前狀態」「下一步」「untracked 檔案」「測試基準數」等皆為當時狀態，v1.3 期間曾有零星補註）。
> v1.3.1 起不再更新；R3 的最終結論以 [rerank design](../../design/v1.2.1-rerank-design.md) §9–§11 為準。
> 文中提到的腳本已封存至 `scripts/archive/v1.2.1/`。

> **用途**：讓**沒有聊天上下文**的新 session,只讀本文件 + repo 就能安全接手。
> 這是操作手冊,不是設計論證 —— 只記**已鎖定的結論**與**下一步動作**。
> **維護規則**:每個 Slice 結束、停止前**必須先更新本文件**再停。

---

## 1. Scope

- **v1.2.1**（patch:純離線層附加,production 零改動,既有 config_hash 全部不變）。
- **只做離線 evaluation 層** —— `evaluation/v11/` 與 `scripts/`。
- **不改 `app/`**、不改 production retrieval、`/api/retrieve` 契約不變、
  正式 collection `factory_knowledge` 永不觸碰。
- v1.3 原保留給 Crawler + OCR/Vision,本工作不佔用該版號。（後續更新:v1.3 版號已用於 Embedding API 切換,Crawler + OCR/Vision 順延至後續版本。）

---

## 2. Locked design decisions（已定案,不得再議）

| 項目 | 決定 |
| --- | --- |
| `rerank_strategy` | `none` \| `cross_encoder`（二元 arm,無中間態） |
| `rerank_top_n` | **5**（由 R0.5 coverage audit 選出,見 §5.1）;**必須 `>= top_k`** |
| `rerank_weight` | **不存在** —— cosine 與 cross-encoder 分數未經校準,線性加權無可比較意義 |
| Primary ranking score | **raw Cross-Encoder logit**（`ranking_score = rerank_score`） |
| `rerank_score_normalized` | `sigmoid(logit)`,**僅供 report / audit**,不作排序鍵或 tie-break 鍵 |
| Tie-break | **完全不動**;raw score 相等時落入既有 5 鍵 deterministic chain |
| `vector_score` | 永遠保留 RAW cosine,不被覆寫 |
| Rerank filtering | **禁止**;rerank 無 admission / filtering 權限 |
| Admission | 保持在 rerank **之前**,以 raw `vector_score` 判定,邏輯未改 |
| `RERANK_BATCH_SIZE` | **固定 = 1**（見 §4 remediation）。runtime 常數,**不進** `RetrievalConfig` / config hash / cache key / search space |
| Production | 維持 **dense-only**,本版本不接 rerank |

### 2.1 Rerank window 語義（W / T）

設 `A` = admission 後、依既有 deterministic ranking key 排序的候選序列。

```
W = A[:rerank_top_n]     -> 送進 cross-encoder,依 raw logit 重排
T = A[rerank_top_n:]     -> 不丟棄,維持原相對順序,接在 rerank(W) 之後
輸出 = (rerank(W) ++ T)[:top_k]
```

- `rerank_applied` 逐筆標記:W 內 `true`,T 內 `false`。
- 因 `rerank_top_n >= top_k`,`|A| > rerank_top_n` 時最終 top_k 全來自 W;
  T 存在的目的是維持「**任何候選都不會被 rerank 移除**」的不變量。

### 2.2 H3 安全不變量（精確敘述）

> rerank stage **不具備 admission 或 filtering 權限**。
> 對任一 case:`results` 為空 ⟺ admitted set `A` 為空。

依據:`evaluation/v11/retrieval_metrics.py:205` 與 `:583-586` ——
`unanswerable_false_positive` 只判定「回傳清單是否為空」,與 relevance / 排序 / 分數無關。
故 A 非空 ⇒ W 非空 ⇒ 輸出非空,FP rate 結構性恆等。
**一旦加入任何 rerank 分數門檻,H3 立刻失效** —— 此禁令不可移除。

### 2.3 identifier-aware 訊號的實際保留範圍（措辭規範）

| 層 | cross_encoder 啟用後 |
| --- | --- |
| candidate pool / admission | **保留**（union 與 `identifier_vector_floor` 未改動） |
| rerank window membership | **保留**（`\|A\| > rerank_top_n` 時,A 的順序由既有 identifier ranking 決定） |
| **window 內** primary ordering | **改由 cross-encoder 決定**（boost/penalty 的排序貢獻在此喪失） |
| tie-break | 形式上保留,實務影響趨近於零 |

**不得**描述成「identifier ranking 影響完全消失」。cross-encoder 接管的是 **window 內的 ordering**。

---

## 3. Model / Fingerprint（R0 實測值）

```
model_name              BAAI/bge-reranker-base
model_revision          2cfc18c9415c912f9d8155881c133215df768a70
num_labels              1
max_length              512
scored_activation       identity
weights_manifest_sha256 65c6915c562321b524d0256ca0b24ccfdc9cc28c0af339b691a4d916e122281b
weights_shard_count     1        (model.safetensors, 1,112,206,140 bytes)
fingerprint_hash        e0dedc0255c2b8a9367c331769664ec0116a85f2c4a8cacb7816a284a3356732
```

- 實作於 `evaluation/v11/rerank_fingerprint.py`（R0 建立,**R1 直接 reuse,不得另寫一份**）。
- **絕不存本機絕對路徑** —— manifest 只存 relative posix path,model name 走
  `stable_model_identifier`。
- `rerank_model` 是**固定版本資訊,不是搜尋維度** → R3 加進 `FORBIDDEN_SEARCH_KEYS`。
- 目錄解析陷阱:`config._name_or_path` 回傳 **repo id 而非本機路徑**;且
  `snapshot_download(local_files_only=True)` 對部分下載的 snapshot 會丟
  `IncompleteSnapshotError`（我們刻意略過 ONNX）。故改用
  `try_to_load_from_cache(repo_id, "config.json")` 取 dirname。

---

## 4. R0 實測發現

### GATE 1 — Activation semantics：**PASSED**

```
num_labels = 1 · CrossEncoder 預設 activation = Sigmoid · 本專案採用 = Identity
raw score 範圍 = [-10.1967, 3.5685]   (落在 [0,1] 外 -> 確為 logit)
sigmoid(raw) vs 預設輸出 delta = 0.000e+00   (確認為 sigmoid 關係)
```

> **必須顯式處理的陷阱**:`predict(activation_fn=None)` 會套 `model.activation_fn`,
> `num_labels=1` 時預設 `torch.nn.Sigmoid`。不顯式傳 `torch.nn.Identity()` 的話,
> raw-logit 主鍵設計會**靜默失效且無錯誤訊號**。`CrossEncoderReranker` 必須永遠顯式傳 Identity。

### GATE 2 — 跨 batch invariance：原門檻 **FAILED**（owner 已裁示 remediation）

32 組固定真實 pair（token 長度 33–312）,原 tolerance `1e-6`:

| 比較 | max_abs_delta | mean | 非零 pair |
| --- | --- | --- | --- |
| b1 vs b8 | **4.292e-06** | 6.59e-07 | 14/32 |
| b1 vs b32 | 3.874e-06 | 7.47e-07 | 13/32 |

**成因已定位**:

| 對照 | 結果 | 推論 |
| --- | --- | --- |
| 完全相同輸入（無 padding 差異）b1 vs b8 | `0.000e+00` | 偏差**來自 padding** |
| 同 batch size 連跑兩次 | b1/b8/b32 皆 `0.000e+00` | 固定組成下**完全 deterministic** |
| float32 ULP @ max\|score\|=10.1969 | `1.216e-06` | 偏差約 **3.5× ULP**,累加順序固有變異 |

兩次獨立執行的 `max_abs_delta` 皆為 `4.292e-06`(bit-stable)→ padding 形狀改變
reduction order 的**確定性**後果,不是隨機抖動。

各 batch size 成本（CPU;變長輸入會 padding 到批內最長,大 batch 反而浪費算力）:

| batch | 1 | 8 | 16 | 32 |
| --- | --- | --- | --- | --- |
| ms/pair | **218.96** | 225.82 | 259.51 | 404.75 |

### Repository Owner remediation decision

**固定 `RERANK_BATCH_SIZE = 1`。** 理由:

1. batch=1 定義上無 padding → padding-induced delta 為 **0**
2. fixed composition 下已證實 deterministic
3. batch=1（218.96 ms/pair）比原訂 batch=16（259.51 ms/pair）**更快**
4. 因此 batch size 維持 runtime constant,**不進** `RetrievalConfig` / config hash /
   cache key / optimizer search space

**跨 batch 的 `<=1e-6` gate 不再是阻塞條件**（batch 已非可變參數）。
原 batch 1/8/32 實驗結果**保留為 audit evidence**,說明「為何固定 batch=1」。
**保留 fixed-input deterministic regression check 作為阻塞檢查。**

---

## 5. 目前 R0 狀態

| 項目 | 狀態 |
| --- | --- |
| Gate 1 activation semantics | ✅ PASSED |
| Batch remediation | ✅ owner 裁示 `RERANK_BATCH_SIZE = 1`,已套入 script |
| Gate 2 fixed-input determinism (batch=1) | ✅ PASSED（repeat `0.0` / reversed-order `0.0`） |
| Batch invariance | ✅ 已轉為 **非阻塞 audit evidence** |
| Latency benchmark（30 uncached, warm-up 3） | ✅ 完成 |
| Baseline retrieval latency | ✅ 完成（in-memory Qdrant） |
| Provisional budget | ✅ 已推導 |
| **R0 整體** | ✅ **完成** |
| **R0.5 window feasibility audit** | ✅ **完成（含 3 項 audit 修正）** |
| **R1 Reranker + Config + Stage** | ✅ **完成**（961 unit tests 通過;R1 review PASSED） |
| **R2 trial runner 整合** | ✅ **完成**（見 §5.3;R2 review PASSED） |
| **R3 search space + quality 比較** | ✅ **完成,待 owner 審核**（見 §5.4） |

> Owner 裁示:`rerank_top_n = 5` FROZEN;先完成 offline quality evaluation;
> 不做 ONNX / OpenVINO / quantization / model swap。

### 5.1 R0.5 — Candidate coverage audit 與 window 選擇

以既有 dataset（`v1.1-coverage-0002`）、既有 retrieval strategy 與既有 `EvidenceMatcher`
（`relevance_level >= 1`）審計。**dataset / relevance labels / threshold / boost / penalty /
floor / multiplier / cap 全部未改**,只把 `top_k` 提高到 20 以便觀察 rank ≤ 20。

**正式選擇依據 — tune + validation only（7 個 answerable case）:**

| arm | answerable | cov@5 | cov@10 | cov@20 |
| --- | --- | --- | --- | --- |
| `dense` | 7 | **7** | 7 | 7 |
| `identifier_aware` | 7 | **7** | 7 | 7 |

→ **`rerank_top_n` = 5,FROZEN**（規則:{5,10,20} 中 coverage 不低於 N=20 的最小值,
須對兩個 arm 同時成立,且**只用 tune+validation**）。
**不是為了速度縮 window**,是 coverage 證據允許。

補充觀察:admitted 集合 `|A|` 中位僅 ~7（max 16）,`rerank_top_n=20` 在多數 case 上
本來就超過 `|A|`,window 實際只有 `|A|` 那麼大。

### 5.1.1 ⚠ Split leakage disclosure（不可移除）

- **existing test split is NO LONGER a pristine blind holdout for `rerank_top_n` selection**
  —— R0.5 audit 期間已檢視其 per-case `first_relevant_rank`。
- **test evidence 不作為 `top_n=5` 的正式選擇依據**;正式依據只有 tune + validation。
- **後續不得利用 test feedback 調整** `rerank_top_n`、threshold、model 或任何其他超參數。
- **未修改 dataset 或 split 來掩蓋此事** —— 以揭露方式留在紀錄上。

（揭露用途:test split 5 個 answerable case 的 cov@5/@10/@20 亦為 5/5/5;
兩個 FRR=2 的 case `eval-e102-001` 與 `eval-e102-confusable` 都落在 test split。）

### 5.2 Feasibility classification

```
                              window 20（R0）    window 5（R0.5）
provisional end-to-end p95      11,491.3 ms         2,222.6 ms
vs 既有 hard constraint 86 ms          ≈134×             ≈25.8×
```

**分類 = B（同時命中 A）**

- **A 成立**:window 20 → 5 使 provisional p95 大幅下降,且 relevant-candidate coverage
  在 tune+validation 上**零損失**。
- **B 成立**:**Current CPU reference implementation fails the project's current production
  latency budget / SLO.**

**四個獨立狀態軸（不得互相推論）:**

| 軸 | 狀態 |
| --- | --- |
| quality feasibility | **unknown** |
| offline evaluation feasibility | **yes** |
| production latency feasibility under current SLO | **no** |
| future optimization feasibility | **not_evaluated** |

> 負面結論**只**適用於「current CPU reference implementation × 目前的 production latency
> budget / SLO」。**不得泛化成 Cross-Encoder universally production-infeasible。**
> 任何最佳化路徑（更小/量化模型、ONNX/OpenVINO、GPU、batching、caching）**皆未評估**。

> ⚠️ **§5.2 的 2,222.6 ms 已於 R2 被實測值取代,見 §5.3。** 該欄位自此只保留為歷史對照,
> **不得**再被引用為 feasibility 依據或 deterministic gate 輸入。

### 5.3 R2 — 實測 end-to-end latency（取代 provisional 估計）

**Evidence artifact:** `docs/reports/v1.2.1/rerank-end-to-end-latency-v1.2.1.json` / `.md`

**Scope:** `local native-Qdrant loopback end-to-end measurement`
（native standalone Qdrant 1.18.3 @ `127.0.0.1:6333`;真實 server process、真實 HTTP/gRPC stack,
但 **loopback RTT**。未使用 Docker —— 本機未開虛擬化。）

量測條件:n=30（warm-up 5 另計並丟棄）、**rerank cache 全程停用且驗證 cache hits = 0**、
`rerank_top_n=5`、`RERANK_BATCH_SIZE=1`、`BAAI/bge-reranker-base`、
fingerprint `e0dedc02…`（與 R0 鎖定值一致）。統計量全部由 raw samples 重算並通過 self-check。

```
                                dense_baseline   dense_rerank   identifier_aware_rerank
p50                                  21.2 ms        491.3 ms          557.8 ms
p95                                  32.8 ms        866.5 ms          917.4 ms
```

**正式 `p95_retrieval_latency_ms` = 866.47 ms**（dense + cross_encoder,uncached）

| 對照 | 值 |
| --- | --- |
| v1.1 既有 hard constraint | 86 ms |
| 實測 / constraint | **10.08×** — **不符合** |
| rerank 淨增量（p95） | 833.6 ms |
| R0/R0.5 provisional 估計 | 2,222.6 ms |
| 實測 / provisional | **0.39×**（provisional **高估** 約 2.6 倍） |

> ⚠️ **Scope limitation（必須隨數字一起引用）:** loopback RTT is cheaper than a remote
> deployment and may underestimate remote production latency. **這不是 universal production
> latency,不得如此描述。**

**四個狀態軸更新後:**

| 軸 | 狀態 |
| --- | --- |
| quality feasibility | **unknown**（R3 才評估） |
| offline evaluation feasibility | **yes** |
| production latency feasibility under current SLO | **no**（866.47 ms > 86 ms,deterministic 判定） |
| future optimization feasibility | **not_evaluated** |

R2 未做、也不得做任何效能最佳化（ONNX / OpenVINO / quantization / model swap / GPU /
調整 `top_n`）。R2 的目的只有 integration + measurement。

> ⚠️ **§5.3 的 per-arm 數字來自 dedicated benchmark（n=30）。** search 內部的 per-trial
> latency 是另一回事:tune n=4 / validation n=5、`latency_measurement_repetitions=1`、
> `policy_confidence=low`,**near-threshold 判定不可信**,不得當作工程結論。詳見 §5.4。

### 5.4 R3 — Search space + quality 比較（實驗已凍結）

**Canonical evidence:** [`docs/reports/v1.2.1/rerank-quality-evaluation-v1.2.1.md`](../../reports/v1.2.1/rerank-quality-evaluation-v1.2.1.md)
**Canonical design:** [`docs/design/v1.2.1-rerank-design.md`](../../design/v1.2.1-rerank-design.md)

四個 frozen arm:`dense` / `dense+CE` / `identifier_aware` / `identifier_aware+CE`。
所有 ranking 參數維持文件化預設值,`rerank_top_n` 固定 5,`rerank_model` 列入
`FORBIDDEN_SEARCH_KEYS`。candidate 生成:4 raw → 4 executable、0 invalid、0 duplicate。

**Quality —— 兩個結論必須分開陳述:**

```
Formal (tune n=4 + validation n=5):
    NO MEASURABLE QUALITY IMPROVEMENT / NO DISCRIMINATION
    —— 兩個 split 已飽和（MRR / recall@1 / hit@1 / exact_code_top1 全為 1.0）

Descriptive (test，已於 R0.5 被 inspected，非 blind holdout):
    PROMISING IMPROVEMENT for identifier_aware+CE
    —— MRR 0.80→1.00、hit@1 0.60→1.00、exact_code_top1 0.50→1.00、
       confusable_code_error_rate 0.50→0.00、無 case 退步
    —— dense+CE 改善較小，且使 eval-e102-002 由 rank 1 退到 2
```

> **Cross-Encoder shows a promising ranking signal, but quality improvement is not
> formally established on the current dataset.**
> 不得寫成「Cross-Encoder proved better」,也不得寫成「reranker failed」。

**H1 / H2 / H3:**

| 假設 | 結果 |
| --- | --- |
| H1 `eval-e102-001` rank 2 → 1 | ✅ **CONFIRMED（descriptive）** —— dense+CE 與 identifier_aware+CE 皆為 1 |
| H2 `eval-e102-confusable` rank 2 → 1 | ✅ **CONFIRMED（descriptive）** —— 兩 arm 皆為 1;error rate 0.50→0.25 / 0.00 |
| H3 rerank 無 admission 權限 | ✅ **HOLDS** —— 28/28 一致、0 violation;unanswerable FP 開關 rerank 完全相同 |

**Production eligibility —— 精確措辭（不得簡化）:**

> On the formal tune/validation gate, rerank candidates are rejected by latency.
> Descriptive test evidence additionally shows that identifier-aware+CE inherits the
> identifier-aware unanswerable false-positive behavior, which reranking is structurally
> unable to fix.

latency 是 formal gate 上實際觸發的約束,但**不是唯一存在的 production concern**:
`identifier_aware+CE` 的 `unanswerable_false_positive_rate = 0.50` 是**繼承自
identifier_aware 的 admission 行為**,由 H3 保證 rerank 結構上無法修正,須在 admission
層處理。因 test split 已被 inspected,此項**不列為新的 confirmatory test failure**,
但也不得被latency 結論掩蓋。

**Latency —— 兩層證據必須分開:**

| 來源 | 用途 | 值 |
| --- | --- | --- |
| **R2 dedicated benchmark（n=30、cache 停用）** | **工程結論** | `dense` 32.83 ms · `dense+CE` **866.47 ms** · `identifier_aware+CE` **917.36 ms** · `identifier_aware` **not independently benchmarked in R2** |
| search 內部 per-trial（n=4/5、repetitions=1、confidence low） | 僅作 gate 輸入 | `dense` 131.2 ms · `dense+CE` 578.2 ms · `identifier_aware` 24.6 ms · `identifier_aware+CE` 520.0 ms |

⚠️ gate 依 validation `p95=131.2 ms` 判定 plain `dense` infeasible。**這不是工程結論** ——
dedicated benchmark 的 dense 為 **32.83 ms**,遠低於 86 ms。該 131.2 ms 是 n=5 的雜訊。
rerank 的判定不受此影響（520–917 ms 與 86 ms 相差一個數量級）。

**狀態軸更新:**

| 軸 | 狀態 |
| --- | --- |
| quality feasibility | **indicated, not formally established**（原 unknown） |
| offline evaluation feasibility | **yes** |
| production latency feasibility under current SLO | **no** |
| future optimization feasibility | **not_evaluated** |

R3 未做任何最佳化（ONNX / OpenVINO / quantization / model swap / GPU / 調 `top_n` /
BM25 / RRF）。

---

## 6. Next exact steps

**R0 / R0.5 / R1 皆已完成。** R1 交付:`reranker.py`、`rerank_stage.py`、`rerank_cache.py`、
config 兩個正交欄位、base 附加欄位、兩個 strategy 接線,以及 81 個新 unit test
（總計 **961 passed**）。既有 no-rerank config hash 已對照 git HEAD 驗證 **byte-identical**。

**R2 亦已完成**（見 §5.3）：trial runner 整合、migration 0009、真實 Qdrant 整合測試
（9/9 passed,native standalone Qdrant 1.18.3,0 skipped）、以及取代 provisional 估計的
實測 end-to-end latency。

**R3 亦已完成**（見 §5.4）：search space 接線、四 arm 比較、deterministic gate。
unit 總計 **998 passed**。實驗已凍結,不再調參、不再重跑 search。

**目前卡在 owner 審核點。** 待決事項:

```
1. 核准 R3 成果
2. 決定 rerank 的定位。已知事實：
   - quality improvement 尚未正式成立（tune/validation 飽和，test 非 blind holdout）
   - p95_retrieval_latency_ms = 866.47 ms，10.08x 超出 86 ms constraint
   - identifier_aware+CE 繼承 identifier_aware 的 unanswerable FP，rerank 結構上無法修正
   可能方向：維持 offline-only、放寬 SLO、或先補一個新的 untouched harder holdout
3. 最佳化路徑（ONNX / OpenVINO / 量化 / 換模型 / GPU）至今 not_evaluated。
   §8 的立場：在新的品質證據值得之前不投入。
```

**不得進入任何後續 slice**,直到上述決定作出。

---

## 7. R1 / R2 / R3 checklist（只記目標、主要檔案、gate）

### R1 — Reranker + Config + Stage ✅ **完成**

- 新增 `retrieval/reranker.py`、`retrieval/rerank_stage.py`（`apply_rerank` / `maybe_rerank`,
  兩個 strategy **共用一份**）、`rerank_cache.py`
- 修改 `retrieval/config.py`、`retrieval/base.py`、兩個 strategy、`retrieval/__init__.py`
- **Gates 全部通過**:`none` canonical dict 對照 git HEAD **byte-identical**;
  H3（非空性一致 + 無 filtering 權限）;W/T 語義;batch=1 / Identity activation regression
- 已知結構性事實:因 config 強制 `rerank_top_n >= top_k`,**tail T 永遠不會進入輸出**;
  T 的存在只為維持「rerank 不移除任何候選」的不變量（測試據此驗證 admitted 物件而非 results）

### R2 — 接上 trial runner（真實模型 + 真實 Qdrant）✅ **完成**

- `real_services.py` 注入 reranker + 正式 SQLite rerank cache（皆惰性建構,未啟用 rerank
  時不載入模型）;`retrieval_metrics.py` 加 `mean/p50/p95_rerank_latency_ms` 與 cache
  hit/miss telemetry（**未啟用時一列都不產生**);`optimizer_repository.py` 加 migration
  **`0009_rerank`**（全域唯一編號、容許 gap:0007=review / 0008=deployment namespace）;
  `report.py` 加 rerank 區塊（strategy/top_n、fingerprint、cache statistics、latency、
  raw/normalized provenance）
- **實際 bump 了 4 處 migration-list 斷言**（原估 2 處):`test_search_repository.py`、
  `test_evaluation_schema_v11.py`、`test_optimizer_repository_slice2.py`、
  `test_deploy_repository.py`。deploy DB 的 list 改為依 version 排序 —— base+0008 直接串接
  會得到 `…0006, 0009, 0008`,與 `applied_migrations()` 的 `ORDER BY version` 讀回順序不一致
- `tests/integration/test_rerank_qdrant.py` — 9 tests,`unique_token()` /
  `drop_collections()` / prefix guard;**只斷言與清理自己的資源**,無 whole-namespace 斷言
- **Gate 結果**:✅ 已實測,見 §5.3。`p95_retrieval_latency_ms = 866.47 ms`
  （scope: local native-Qdrant loopback);R0 provisional 2,222.6 ms 到此作廢

**R2 環境註記:** 本機未開虛擬化 → Docker/WSL2 不可用。改用 Qdrant 官方 Windows MSVC
binary（v1.18.3）以 standalone 方式執行,storage 置於 `D:\qdrant-v121-test`（repo 外、短路徑)。
早期曾把 storage 放在很深的 scratchpad 路徑,導致 Gridstore `os error 3` —— 成因是 Windows
**MAX_PATH 260** 溢位（最深路徑達 265 字元),非程式缺陷;縮短 storage 路徑即解決,
**未修改 registry / LongPathsEnabled / 任何系統設定**。

### R3 — 搜尋空間整合 + 比較 + 文件 ✅ **完成**

- `search_config.py`:`ALLOWED_RETRIEVAL_SEARCH_KEYS` += `rerank_strategy` / `rerank_top_n`;
  `FORBIDDEN_SEARCH_KEYS` += `rerank_model`
- `search_space.py`:`RERANK_ONLY_FIELDS` conditional projection,比照 `IDENTIFIER_ONLY_FIELDS`;
  rerank 與 strategy **正交**,故 projection 為獨立分支（不併入 dense 分支）
- `evaluation/configs/v121-rerank-comparison.json`（**四** arm 同一 search:dense /
  dense+CE / identifier_aware / identifier_aware+CE);
  `docs/design/v1.2.1-rerank-design.md`;`docs/reports/v1.2.1/rerank-quality-evaluation-v1.2.1.md`;
  README + `api-reference.md` 更新為「離線層有 reranker,production 仍 dense-only」
- **Gate 結果**:deterministic gate 使用 R2 實測值,未用 R0 provisional。
  兩個 rerank arm 通過全部 quality / safety constraint,僅 latency 不過。見 §5.4

### 預先登記的假設 —— 結果（不得事後修改假設本身）

| 假設 | 預先登記內容 | 結果 |
| --- | --- | --- |
| **H1** | `eval-e102-001` `first_relevant_rank` 由 2 → 1 | ✅ **CONFIRMED（descriptive）** |
| **H2** | `confusable_code_error_rate` 下降 | ✅ **CONFIRMED（descriptive）** 0.50 → 0.25（dense+CE）/ 0.00（identifier_aware+CE） |
| **H3** | `unanswerable_false_positive_rate` 不變（結構性保證） | ✅ **HOLDS** 28/28 一致、0 violation |
| **H4** | uncached p95 上升 | ✅ **CONFIRMED** 32.83 → 866.47 ms（dense → dense+CE,n=30） |

H1 / H2 只在**已被 inspected 的 test split** 上成立,故為 descriptive 支持證據,
**不是 confirmatory proof**。formal split（tune+validation）已飽和,無鑑別力。

**允許「假設不成立、候選被拒絕」** —— 那是有效結果,必須如實報告。本次四項假設皆成立,
但**這不等於品質改善已被證實**（見 §5.4 的措辭規範）。

---

## 8. Hard prohibitions

- ❌ 改 `app/` 任何檔案;改 production retrieval 行為或 `/api/retrieve` 契約
- ❌ 實作 BM25 / sparse / RRF —— R3 **未**證明訊號互補（formal split 飽和,無鑑別力）,
  故條件式啟動的前提未達成,仍為 future work
- ❌ 任何 LLM 呼叫（本工作全程不需要 API key）
- ❌ 為了讓 reranker 贏而修改 dataset / offsets / splits
- ❌ 任何 rerank score filtering（會破壞 H3）
- ❌ 用 cached latency 當 feasibility latency;用 R0 provisional budget 當 deterministic gate 依據
- ❌ commit / push / tag,除非明確核准
- ❌ 跑 `python -m evaluation.evaluate_retrieval`（會覆寫 `evaluation/results.json`）
  （後續更新：該檔已移至 `docs/reports/v1.0/retrieval-eval-v1.0.json` 作為歷史快照，腳本預設改輸出至 gitignored 的 `evaluation/runs/`，不再覆寫受追蹤檔案。）
- ❌ whole-namespace 的 Qdrant 斷言或清理

---

## 8.1 Future work（**只登記,不實作**）

完整敘述見 [`docs/design/v1.2.1-rerank-design.md` § 12](../../design/v1.2.1-rerank-design.md#12-future-work)。

**A. Evaluation dataset —— 阻塞其餘一切的前提**

- tune / validation 目前**已飽和**,無法偵測任何 ranking 改善
- 現有 test split **已非 pristine**（R0.5 已檢視其 per-case rank）
- confirmatory 結論需要一個**全新、未被碰過、更難的 holdout**
- 在該資料集存在前,任何進一步的 rerank 調參都是在對雜訊最佳化

**B. Performance —— 僅在新的品質證據值得時才研究**

ONNX / OpenVINO / 量化 / 更小的 reranker / GPU。**現在不得實作。**
`future_optimization_feasibility` 維持 `not_evaluated`。R0 的負面 latency 結論僅適用於
「current CPU reference implementation × 目前 SLO」,**不得**泛化為
「Cross-Encoder rerank 普遍不可行」。

**C. Retrieval**

BM25 / sparse / RRF 仍為 future work。

**D. Admission-layer false positives**

`identifier_aware` 的 unanswerable FP 屬 **admission** 行為,H3 保證 rerank 無法修正;
若要處理必須在其發生處（admission）處理。

---

## 9. Current working-tree files（皆為 untracked 新檔）

**新增（untracked）:**

```
docs/history/v1.2.1/rerank-runbook.md            <- 本文件
evaluation/rerank-latency-baseline-v1.2.1.json   (後續已移至 docs/reports/)
evaluation/rerank-latency-baseline-v1.2.1.md     (後續已移至 docs/reports/)
evaluation/v11/rerank_fingerprint.py
evaluation/v11/rerank_cache.py
evaluation/v11/retrieval/reranker.py
evaluation/v11/retrieval/rerank_stage.py
scripts/archive/v1.2.1/derive_rerank_latency_budget.py
tests/unit/test_rerank_{config,stage,strategies,cache,reranker}.py
```

**修改（additive-only,R1）:**

```
evaluation/v11/retrieval/__init__.py                 (+ 匯出)
evaluation/v11/retrieval/base.py                     (+ 附加欄位，條件式輸出)
evaluation/v11/retrieval/config.py                   (+ 兩個正交欄位)
evaluation/v11/retrieval/dense_strategy.py           (admission 後接線)
evaluation/v11/retrieval/identifier_aware_strategy.py(admission 後接線)
```

`app/` **零改動**。

---

## 10. Resume protocol（每個新 session 開頭照做）

1. 讀本 runbook。
2. `git status --porcelain` — 確認工作樹狀態與 §9 相符。
3. `git rev-parse HEAD` / `git rev-parse --abbrev-ref HEAD` — 確認 branch 與 HEAD。
4. 讀 `docs/reports/v1.2.1/rerank-latency-baseline-v1.2.1.md` 的 **Gate status** 區塊,
   確認目前進度與 §5 相符。
5. **只繼續目前的 Slice**,不提前進入下一個。
6. Slice 邊界:**先更新本 runbook（§5 狀態表 + §6 下一步）再停止**。

### 環境

```powershell
# Python 一律用 venv;離線執行（模型已在 HF cache）
# v1.3.0 起 sentence-transformers / transformers 為 optional extra,需先安裝:
.venv/Scripts/python.exe -m pip install -e ".[rerank]"
$env:HF_HUB_OFFLINE=1; $env:TRANSFORMERS_OFFLINE=1
.venv/Scripts/python.exe scripts/archive/v1.2.1/derive_rerank_latency_budget.py --repeats 30 --warmup 3 --pairs 32
.venv/Scripts/python.exe -m pytest tests/unit -q          # 基準:880 passed
```

- `git` 不在 PowerShell PATH —— 用 Bash tool。
- **CRLF gotcha**:`tests/unit/test_dataset_coverage_v2.py` 的 sha 斷言若失敗,
  是 `core.autocrlf` 造成,不是程式錯誤。
- Docker 目前未啟動;R0 **不需要** Docker（baseline retrieval 用 in-memory Qdrant,
  已知偏差:無網路 round-trip → 低估真實檢索成本）。production snapshot 在 Docker
  未啟動時記為 unreachable —— 合法狀態,判定依據是 **after == before**,非硬編數字。
