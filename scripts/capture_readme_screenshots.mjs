// 擷取 README 使用的 v1.3.1 介面截圖（文件用工具，不屬於產品程式碼）。
//
// 本腳本只操作「已啟動」的服務（SHOT_BASE_URL），不自行啟動 API、Qdrant 或 LLM；
// 獨立環境的啟動方式與實際擷取紀錄見 docs/screenshots/README.md。
//
// 三種模式，輸出檔名前綴固定，用來區分資料來源：
//   retrieval  real-*：真實 Embedding（未設定 LLM）— 上傳 sample_docs、文件清單、向量檢索、無結果
//   rag        real-*：真實 Embedding + 真實 LLM — RAG 問答、文件外事實拒答
//   demo       demo-*：Retrieval Optimizer 四個子分頁，資料為 seeder 產生的 demo fixture
//
// 用法：
//   SHOT_BASE_URL=http://127.0.0.1:8098 node scripts/capture_readme_screenshots.mjs retrieval
//   SHOT_OUT_DIR 可改輸出位置（預設 docs/screenshots/v1.3.1）。
import { mkdirSync, readdirSync } from "node:fs";
import { join, resolve } from "node:path";
import { chromium } from "@playwright/test";

const MODE = process.argv[2];
const BASE = process.env.SHOT_BASE_URL || "http://127.0.0.1:8098";
const OUT = process.env.SHOT_OUT_DIR || "docs/screenshots/v1.3.1";
const SAMPLE_DIR = resolve("sample_docs");
// 所有截圖使用相同視窗與比例（1280×800，16:10），只擷取可視範圍。
const VIEWPORT = { width: 1280, height: 800 };

const Q_E102 = "設備出現 E102 警報時，應該如何處理？";
const Q_UNRELATED = "公司員工餐廳今天的午餐菜單是什麼？";
const Q_NOT_IN_DOCS = "E102 感測器通訊異常的原廠保固期是多久？";

async function shot(page, name) {
  await page.screenshot({ path: join(OUT, `${name}.png`) });
  console.log("wrote", join(OUT, `${name}.png`));
}

async function openTab(page, tab) {
  await page.click(`.tab[data-tab="${tab}"]`);
  await page.waitForSelector(`#panel-${tab}.active`);
}

async function retrieval(page) {
  await openTab(page, "documents");
  for (const f of readdirSync(SAMPLE_DIR).sort()) {
    await page.setInputFiles("#file-input", join(SAMPLE_DIR, f));
    const done = page.waitForResponse((r) => r.url().includes("/api/documents") && r.request().method() === "POST", { timeout: 180_000 });
    await page.click("#upload-btn");
    const r = await done;
    console.log("upload", f, r.status());
  }
  await page.click("#refresh-docs");
  await page.waitForTimeout(1000);
  await shot(page, "real-01-documents");

  await openTab(page, "retrieve");
  await page.fill("#retrieve-q", Q_E102);
  await page.click("#retrieve-btn");
  await page.waitForResponse((r) => r.url().includes("/api/retrieve"));
  await page.waitForTimeout(500);
  await shot(page, "real-02-retrieval-e102");

  await page.fill("#retrieve-q", Q_UNRELATED);
  await page.click("#retrieve-btn");
  await page.waitForResponse((r) => r.url().includes("/api/retrieve"));
  await page.waitForTimeout(500);
  await shot(page, "real-03-retrieval-unrelated");
}

async function ask(page, q) {
  await page.fill("#query-q", q);
  const done = page.waitForResponse((r) => r.url().includes("/api/query"), { timeout: 120_000 });
  await page.click("#query-btn");
  const r = await done;
  console.log("query", r.status());
  await page.waitForTimeout(500);
}

async function rag(page) {
  await openTab(page, "query");
  await ask(page, Q_E102);
  await shot(page, "real-04-rag-e102");
  await ask(page, Q_NOT_IN_DOCS);
  await shot(page, "real-05-rag-not-in-docs");
}

async function demo(page) {
  await openTab(page, "optimizer");
  await page.waitForSelector("#opt-subpanel-overview .opt-card");
  await shot(page, "demo-01-optimizer-overview");
  await page.click('.subtab[data-sub="search"]');
  await page.waitForSelector("#opt-subpanel-search .opt-table");
  await shot(page, "demo-02-search-results");
  await page.click('.subtab[data-sub="review"]');
  await page.waitForSelector("#opt-subpanel-review .opt-table");
  await shot(page, "demo-03-human-review");
  await page.click('.subtab[data-sub="deploy"]');
  await page.waitForSelector('[data-testid="apply-blocked"]');
  await shot(page, "demo-04-deployment-blocked");
}

const MODES = { retrieval, rag, demo };

async function main() {
  if (!MODES[MODE]) throw new Error(`mode must be one of: ${Object.keys(MODES).join(", ")}`);
  mkdirSync(OUT, { recursive: true });
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: VIEWPORT, deviceScaleFactor: 1 });
  await page.goto(`${BASE}/`);
  await page.waitForTimeout(1500); // 等 /ready 狀態與 LLM banner 更新
  await MODES[MODE](page);
  await browser.close();
}

main().catch((e) => { console.error(e); process.exitCode = 1; });
