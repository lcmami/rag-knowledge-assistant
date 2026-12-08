"""前端正式入口為 `/`；工具不得再以 `/static/index.html` 開啟頁面（v1.3.1 修正）。

v1.3 起 index.html 以相對路徑載入 `static/app.js`；若從 `/static/index.html` 開啟，
資源會解析成 `/static/static/app.js` 而 404，頁面不會執行任何 JS。
`scripts/capture_optimizer_screenshots.mjs` 在 v1.3.0 仍使用舊入口，因此失效（實跑驗證見 v1.3.1 驗收紀錄）。
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_index_html_uses_relative_static_paths():
    html = (ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")
    assert 'src="static/app.js"' in html
    assert 'href="static/styles.css"' in html


def test_screenshot_script_opens_root_entrypoint():
    js = (ROOT / "scripts" / "capture_optimizer_screenshots.mjs").read_text(encoding="utf-8")
    code = "\n".join(l for l in js.splitlines() if not l.lstrip().startswith("//"))
    assert "/static/index.html" not in code
    assert re.search(r"page\.goto\(`\$\{BASE\}/`\)", code)
    assert re.search(r"fetch\(`\$\{BASE\}/`\)", code)


def test_e2e_fixtures_open_root_entrypoint():
    ts = (ROOT / "tests" / "e2e" / "fixtures.ts").read_text(encoding="utf-8")
    code = "\n".join(l for l in ts.splitlines() if not l.lstrip().startswith("//"))
    assert "/static/index.html" not in code
