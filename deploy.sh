#!/usr/bin/env bash
# 一鍵部署：在已安裝 Docker 的主機上，以 Docker Compose 建置並啟動 API + Qdrant。
#
# 適用：Linux（Docker Engine + compose plugin）、macOS / Windows（Docker Desktop；
# Windows 請在 Git Bash 或 WSL 執行）。
#
# 用法（於專案根目錄）：
#   bash deploy.sh
#
# 流程：檢查相依 → 檢查 .env（首次執行會由 .env.example 產生並要求填寫 Embedding 設定）
#       → build → up → 等待 /health → 檢查 /ready → 以 /api/retrieve 驗證 Embedding 端點可連線。
# 任何一步失敗都會以非 0 結束並顯示原因與 API log；只有全部通過才顯示「部署完成」。
#
# 環境變數：
#   DEPLOY_API_URL      API 位址（預設 http://localhost:8000）
#   DEPLOY_WAIT_SECONDS 等待 /health 的秒數上限（預設 180）
set -euo pipefail

cd "$(dirname "$0")"

API_URL="${DEPLOY_API_URL:-http://localhost:8000}"
WAIT_SECONDS="${DEPLOY_WAIT_SECONDS:-180}"

fail() {
  echo >&2
  echo "部署失敗：$*" >&2
  exit 1
}

show_api_logs() {
  echo >&2
  echo "--- docker compose ps ---" >&2
  docker compose ps >&2 || true
  echo "--- api log（最後 60 行）---" >&2
  docker compose logs --tail 60 api >&2 || true
}

# 讀取 .env 中最後一個 KEY=VALUE（去除行尾 CR 與成對引號；不 source，避免執行任意內容）。
env_value() {
  local line
  line="$(grep -E "^[[:space:]]*$1=" .env | tail -n 1 || true)"
  line="${line#*=}"
  line="${line%$'\r'}"
  line="${line#\"}"; line="${line%\"}"
  line="${line#\'}"; line="${line%\'}"
  printf '%s' "$line"
}

echo "==> [1/7] 檢查相依工具"
command -v docker >/dev/null 2>&1 || fail "找不到 docker，請先安裝 Docker（Linux：Docker Engine；Windows/macOS：Docker Desktop）。"
docker compose version >/dev/null 2>&1 || fail "找不到 docker compose plugin（需 Compose v2：docker compose ...）。"
docker info >/dev/null 2>&1 || fail "無法連線 Docker daemon，請確認 Docker 已啟動且目前使用者有權限。"
command -v curl >/dev/null 2>&1 || fail "找不到 curl（用於健康檢查）。"
echo "    docker / docker compose / curl 皆可用"

echo "==> [2/7] 檢查 .env"
if [ ! -f .env ]; then
  cp .env.example .env
  fail "已由 .env.example 產生 .env。請先填入 EMBEDDING_BASE_URL / EMBEDDING_API_KEY / EMBEDDING_DIMENSION（範例見 .env 註解，Docker 內連主機 Ollama 請用 http://host.docker.internal:11434/v1），再重新執行 bash deploy.sh。"
fi
missing=()
for key in EMBEDDING_BASE_URL EMBEDDING_API_KEY EMBEDDING_DIMENSION; do
  [ -n "$(env_value "$key")" ] || missing+=("$key")
done
if [ "${#missing[@]}" -gt 0 ]; then
  fail ".env 缺少必要的 Embedding 設定：${missing[*]}。未設定時文件上傳、檢索與問答都無法使用。"
fi
dim="$(env_value EMBEDDING_DIMENSION)"
case "$dim" in
  ''|*[!0-9]*|0) fail "EMBEDDING_DIMENSION 必須是正整數（目前為 '${dim}'）。" ;;
esac
base_url="$(env_value EMBEDDING_BASE_URL)"
case "$base_url" in
  *localhost*|*127.0.0.1*)
    fail "EMBEDDING_BASE_URL=${base_url} 在容器內指向容器自己；連到主機服務請改用 http://host.docker.internal:<port>/v1。" ;;
esac
llm_ready=1
for key in LLM_BASE_URL LLM_API_KEY LLM_MODEL; do
  [ -n "$(env_value "$key")" ] || llm_ready=0
done
if [ "$llm_ready" -eq 0 ]; then
  echo "    注意：LLM_* 未完整設定 → /api/query 將回 503 LLM_NOT_CONFIGURED（文件管理與 /api/retrieve 不受影響）"
fi
echo "    Embedding 設定完整（${base_url}，${dim} 維）"

echo "==> [3/7] 建立 image（首次約 3-8 分鐘）"
docker compose build || fail "docker compose build 失敗。"

echo "==> [4/7] 啟動服務（背景）"
docker compose up -d || { show_api_logs; fail "docker compose up 失敗。"; }

echo "==> [5/7] 等待 API /health（最多 ${WAIT_SECONDS} 秒）"
deadline=$(( $(date +%s) + WAIT_SECONDS ))
healthy=0
while [ "$(date +%s)" -lt "$deadline" ]; do
  if curl -sf "${API_URL}/health" >/dev/null 2>&1; then
    healthy=1
    break
  fi
  if ! docker compose ps --status running --services 2>/dev/null | grep -qx api; then
    show_api_logs
    fail "api 容器未在執行（可能於啟動時結束，例如 Qdrant collection 維度與 EMBEDDING_DIMENSION 不符）。"
  fi
  sleep 3
done
if [ "$healthy" -ne 1 ]; then
  show_api_logs
  fail "${WAIT_SECONDS} 秒內 ${API_URL}/health 沒有回應。"
fi
echo "    /health 正常"

echo "==> [6/7] 檢查 /ready"
ready_body="$(curl -s "${API_URL}/ready" || true)"
echo "    ${ready_body}"
check() {
  printf '%s' "$ready_body" | grep -q "\"$1\":\"$2\""
}
problems=()
check qdrant ok || problems+=("qdrant")
check collection ok || problems+=("collection")
check embedding loaded || problems+=("embedding")
check metadata_db ok || problems+=("metadata_db")
if [ "${#problems[@]}" -gt 0 ]; then
  show_api_logs
  fail "/ready 檢查未通過：${problems[*]}。"
fi
check llm_config ok || echo "    注意：llm_config 未就緒（/api/query 停用），其餘依賴正常"

echo "==> [7/7] 驗證 Embedding 端點（POST /api/retrieve）"
tmp_body="$(mktemp)"
retrieve_status="$(curl -s -o "$tmp_body" -w '%{http_code}' \
  -H 'Content-Type: application/json' \
  -d '{"question":"deploy smoke check","top_k":1}' \
  "${API_URL}/api/retrieve" || true)"
retrieve_body="$(cat "$tmp_body" 2>/dev/null || true)"
rm -f "$tmp_body"
if [ "$retrieve_status" != "200" ]; then
  echo "    HTTP ${retrieve_status}：${retrieve_body}" >&2
  show_api_logs
  fail "API 無法透過 ${base_url} 產生 embedding（請確認 Embedding 服務已啟動、模型已下載，且容器可連到該位址）。"
fi
echo "    /api/retrieve 正常（Embedding 端點可用）"

echo
echo "部署完成。"
echo "  - 前端 / API: ${API_URL}"
echo "  - API 文件:   ${API_URL}/docs"
echo "  - Qdrant:     http://localhost:6333"
echo "  - Log:        docker compose logs -f api"
