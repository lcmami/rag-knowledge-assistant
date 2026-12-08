"""deploy.sh 的檢查與錯誤回報（v1.3.1 修正）。

v1.3.0 缺陷：
- 由 .env.example 產生 .env 後直接 build / up，未檢查必要的 EMBEDDING_* 設定；
- 不檢查 curl；
- /health 180 秒都沒回應時仍印出「部署完成」並以 0 結束。

以 stub 的 ``docker`` / ``curl`` 放在 PATH 最前面執行真實 deploy.sh，
不需要 Docker、不連網、不建置 image。
"""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _find_bash() -> str | None:
    candidates = [shutil.which("bash")]
    if os.name == "nt":
        candidates = [
            r"C:\Program Files\Git\bin\bash.exe",
            r"C:\Program Files\Git\usr\bin\bash.exe",
        ] + candidates
    for c in candidates:
        # 排除 WSL 啟動器（System32\bash.exe）：它看不到 Windows 端的 PATH stub。
        if c and Path(c).exists() and "system32" not in c.lower():
            return c
    return None


BASH = _find_bash()
pytestmark = pytest.mark.skipif(BASH is None, reason="需要 bash（Linux / Git Bash）")

FAKE_DOCKER = r"""#!/usr/bin/env bash
echo "docker $*" >> "$FAKE_LOG"
case "$*" in
  "compose version") exit 0 ;;
  "info") exit 0 ;;
  "compose build") exit "${FAKE_BUILD_RC:-0}" ;;
  "compose up -d") exit 0 ;;
  "compose ps --status running --services") [ "${FAKE_API_RUNNING:-1}" = 1 ] && echo api; exit 0 ;;
  *) exit 0 ;;
esac
"""

FAKE_CURL = r"""#!/usr/bin/env bash
out=""; fmt=""; url=""
while [ $# -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    -w) fmt="$2"; shift 2 ;;
    -H|-d) shift 2 ;;
    -*) shift ;;
    *) url="$1"; shift ;;
  esac
done
echo "curl $url" >> "$FAKE_LOG"
[ "${FAKE_API_UP:-1}" = 1 ] || exit 7
case "$url" in
  */health) echo '{"status":"ok"}' ;;
  */ready) echo "${FAKE_READY:-{\"status\":\"ready\",\"checks\":{\"qdrant\":\"ok\",\"collection\":\"ok\",\"embedding\":\"loaded\",\"metadata_db\":\"ok\",\"llm_config\":\"ok\"}}}" ;;
  */api/retrieve)
    body='{"results":[],"retrieval_time_ms":1}'
    code="${FAKE_RETRIEVE_CODE:-200}"
    [ "$code" = 200 ] || body='{"error":{"code":"EMBEDDING_ERROR"}}'
    if [ -n "$out" ]; then printf '%s' "$body" > "$out"; else printf '%s' "$body"; fi
    [ -n "$fmt" ] && printf '%s' "$code" ;;
esac
exit 0
"""

CONFIGURED_ENV = """EMBEDDING_BASE_URL=http://host.docker.internal:11434/v1
EMBEDDING_API_KEY=ollama
EMBEDDING_DIMENSION=1024
LLM_BASE_URL=https://llm.example/v1
LLM_API_KEY=k
LLM_MODEL=m
"""


@pytest.fixture
def workdir(tmp_path):
    shutil.copy(ROOT / "deploy.sh", tmp_path / "deploy.sh")
    shutil.copy(ROOT / ".env.example", tmp_path / ".env.example")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name, body in (("docker", FAKE_DOCKER), ("curl", FAKE_CURL)):
        p = bindir / name
        p.write_text(body, encoding="utf-8", newline="\n")
        p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return tmp_path


def _env(workdir: Path, **fake_env) -> dict:
    env = dict(os.environ)
    bindir = (workdir / "bin").as_posix()
    if os.name == "nt" and bindir[1:3] == ":/":
        # Git Bash 的 PATH 使用 /d/... 形式。
        bindir = "/" + bindir[0].lower() + bindir[2:]
    env.update(
        FAKE_LOG=(workdir / "calls.log").as_posix(),
        DEPLOY_WAIT_SECONDS="4",
        STUB_BIN=bindir,
        **{k: str(v) for k, v in fake_env.items()},
    )
    return env


def _run(workdir: Path, env_file: str | None = None, **fake_env) -> subprocess.CompletedProcess:
    if env_file is not None:
        (workdir / ".env").write_text(env_file, encoding="utf-8", newline="\n")
    env = _env(workdir, **fake_env)
    return subprocess.run(
        [BASH, "-c", 'export PATH="$STUB_BIN:$PATH"; bash ./deploy.sh'],
        cwd=workdir, env=env, capture_output=True, text=True, encoding="utf-8", timeout=60,
    )


def _calls(workdir: Path) -> str:
    log = workdir / "calls.log"
    return log.read_text(encoding="utf-8") if log.exists() else ""


def test_first_run_creates_env_and_stops_before_build(workdir):
    r = _run(workdir)
    assert r.returncode != 0
    assert (workdir / ".env").exists()
    assert "EMBEDDING_BASE_URL" in r.stderr
    assert "compose build" not in _calls(workdir)
    assert "部署完成" not in r.stdout


def test_missing_embedding_settings_fail_before_build(workdir):
    r = _run(workdir, env_file="EMBEDDING_BASE_URL=http://host.docker.internal:11434/v1\n")
    assert r.returncode != 0
    assert "EMBEDDING_API_KEY" in r.stderr and "EMBEDDING_DIMENSION" in r.stderr
    assert "compose build" not in _calls(workdir)


@pytest.mark.parametrize("dim", ["0", "abc", "-5"])
def test_invalid_dimension_fails(workdir, dim):
    env = CONFIGURED_ENV.replace("EMBEDDING_DIMENSION=1024", f"EMBEDDING_DIMENSION={dim}")
    r = _run(workdir, env_file=env)
    assert r.returncode != 0
    assert "EMBEDDING_DIMENSION" in r.stderr


def test_localhost_embedding_url_is_rejected_for_containers(workdir):
    env = CONFIGURED_ENV.replace("host.docker.internal", "localhost")
    r = _run(workdir, env_file=env)
    assert r.returncode != 0
    assert "host.docker.internal" in r.stderr


def test_crlf_env_file_is_accepted(workdir):
    r = _run(workdir, env_file=CONFIGURED_ENV.replace("\n", "\r\n"))
    assert r.returncode == 0, r.stderr
    assert "部署完成" in r.stdout


def test_missing_curl_fails(workdir):
    (workdir / "bin" / "curl").unlink()
    # PATH 只含 stub docker 與 bash / dirname 的 wrapper（deploy.sh 在 curl 檢查前只用到這些；
    # stub 以 /usr/bin/env bash 啟動），確保系統內建的 curl 不會被找到。
    script = (
        'B="$(command -v bash)"; mkdir -p tools; '
        'for t in bash dirname; do '
        'printf \'#!%s\\nexec "%s" "$@"\\n\' "$B" "$(command -v $t)" > tools/$t; chmod +x tools/$t; '
        'done; '
        'PATH="$STUB_BIN:$PWD/tools" "$B" ./deploy.sh'
    )
    r = subprocess.run(
        [BASH, "-c", script], cwd=workdir, env=_env(workdir),
        capture_output=True, text=True, encoding="utf-8", timeout=60,
    )
    assert r.returncode != 0
    assert "curl" in r.stderr
    assert "compose build" not in _calls(workdir)


def test_health_timeout_reports_failure_not_success(workdir):
    r = _run(workdir, env_file=CONFIGURED_ENV, FAKE_API_UP=0)
    assert r.returncode != 0
    assert "部署完成" not in r.stdout
    assert "/health" in r.stderr
    assert "compose logs" in _calls(workdir)


def test_api_container_exit_is_detected(workdir):
    r = _run(workdir, env_file=CONFIGURED_ENV, FAKE_API_UP=0, FAKE_API_RUNNING=0)
    assert r.returncode != 0
    assert "api 容器未在執行" in r.stderr


def test_ready_embedding_not_configured_fails(workdir):
    ready = ('{"status":"not_ready","checks":{"qdrant":"ok","collection":"unknown",'
             '"embedding":"not_configured","metadata_db":"ok","llm_config":"ok"}}')
    r = _run(workdir, env_file=CONFIGURED_ENV, FAKE_READY=ready)
    assert r.returncode != 0
    assert "embedding" in r.stderr and "collection" in r.stderr
    assert "部署完成" not in r.stdout


def test_llm_not_configured_is_only_a_warning(workdir):
    env = "\n".join(l for l in CONFIGURED_ENV.splitlines() if not l.startswith("LLM_")) + "\n"
    ready = ('{"status":"not_ready","checks":{"qdrant":"ok","collection":"ok",'
             '"embedding":"loaded","metadata_db":"ok","llm_config":"error"}}')
    r = _run(workdir, env_file=env, FAKE_READY=ready)
    assert r.returncode == 0, r.stderr
    assert "LLM_NOT_CONFIGURED" in r.stdout
    assert "部署完成" in r.stdout


def test_unreachable_embedding_endpoint_fails(workdir):
    r = _run(workdir, env_file=CONFIGURED_ENV, FAKE_RETRIEVE_CODE=500)
    assert r.returncode != 0
    assert "embedding" in r.stderr.lower()
    assert "部署完成" not in r.stdout


def test_build_failure_stops(workdir):
    r = _run(workdir, env_file=CONFIGURED_ENV, FAKE_BUILD_RC=1)
    assert r.returncode != 0
    assert "build" in r.stderr
    assert "compose up -d" not in _calls(workdir)


def test_happy_path_reports_success(workdir):
    r = _run(workdir, env_file=CONFIGURED_ENV)
    assert r.returncode == 0, r.stderr
    assert "部署完成" in r.stdout
    calls = _calls(workdir)
    assert "compose build" in calls and "compose up -d" in calls and "/api/retrieve" in calls
