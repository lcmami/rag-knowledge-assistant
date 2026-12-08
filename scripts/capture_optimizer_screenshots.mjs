// 擷取 Retrieval Optimizer UI 的 demo 截圖（v1.1 Slice 8 §十九）。
//
// v1.3.1：v1.3 起前端資源改為相對路徑，正式入口為 `/`；改由 `/` 載入
// （先前開 `/static/index.html` 會讓 static/app.js 解析成 /static/static/app.js 而 404）。
//
// 使用真實 FastAPI + 真實 read-only API，資料來自 seeder 產生的 demo fixture
// （demo_fixture=true，非真實 production run）。不需 Qdrant / LLM。
//
// 前置：先產生 fixture：
//   .venv/Scripts/python -m scripts.seed_optimizer_ui_demo --output-dir evaluation/demo --overwrite
// 執行（預設輸出到 gitignored 的 evaluation/runs/optimizer-screenshots/；可用 SCREENSHOT_OUT_DIR 改輸出位置）：
//   node scripts/capture_optimizer_screenshots.mjs
//   SCREENSHOT_OUT_DIR=/tmp/shots node scripts/capture_optimizer_screenshots.mjs
//
// README 使用的截圖改由 scripts/capture_readme_screenshots.mjs 產生（docs/screenshots/v1.3.1/）；
// 先前此腳本輸出的 v1.1 截圖已移至 docs/history/v1.1/screenshots/ 作為歷史紀錄，不再覆寫。
import { spawn } from "node:child_process";
import { mkdirSync } from "node:fs";
import { setTimeout as sleep } from "node:timers/promises";
import { chromium } from "@playwright/test";

const PORT = 8097;
const PY = process.platform === "win32" ? ".venv\\Scripts\\python.exe" : ".venv/bin/python";
const OUT = process.env.SCREENSHOT_OUT_DIR || "evaluation/runs/optimizer-screenshots";
const BASE = `http://127.0.0.1:${PORT}`;

const env = {
  ...process.env,
  SKIP_STARTUP_SERVICES: "1",
  PYTHONPATH: ".",
  OPTIMIZER_SEARCH_DB_PATH: "evaluation/demo/optimizer-demo.search.db",
  OPTIMIZER_REVIEW_DB_PATH: "evaluation/demo/optimizer-demo.review.db",
  OPTIMIZER_DEPLOYMENT_DB_PATH: "evaluation/demo/optimizer-demo.deployment.db",
};

const server = spawn(PY, ["-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", String(PORT)], {
  env, stdio: "inherit",
});

async function waitReady() {
  for (let i = 0; i < 60; i++) {
    try {
      const r = await fetch(`${BASE}/`);
      if (r.ok) return;
    } catch (_) { /* not up yet */ }
    await sleep(500);
  }
  throw new Error("server did not start");
}

async function main() {
  await waitReady();
  mkdirSync(OUT, { recursive: true });
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1100, height: 900 } });
  await page.goto(`${BASE}/`);
  await page.click('.tab[data-tab="optimizer"]');
  await page.waitForSelector("#opt-subpanel-overview .opt-card");
  await page.screenshot({ path: `${OUT}/optimizer-overview.png`, fullPage: true });

  await page.click('.subtab[data-sub="search"]');
  await page.waitForSelector("#opt-subpanel-search .opt-table");
  await page.screenshot({ path: `${OUT}/search-comparison.png`, fullPage: true });

  await page.click('.subtab[data-sub="review"]');
  await page.waitForSelector("#opt-subpanel-review .opt-table");
  await page.screenshot({ path: `${OUT}/human-review.png`, fullPage: true });

  await page.click('.subtab[data-sub="deploy"]');
  await page.waitForSelector('[data-testid="apply-blocked"]');
  await page.screenshot({ path: `${OUT}/deployment-blocked.png`, fullPage: true });

  await browser.close();
  console.log("screenshots written to", OUT);
}

main()
  .catch((e) => { console.error(e); process.exitCode = 1; })
  .finally(() => { server.kill(); });
