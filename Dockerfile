FROM python:3.12-slim

WORKDIR /app

# 所有 Python 相依（含 PyMuPDF）在 linux/amd64、linux/arm64 皆有預編譯 wheel，
# 不需安裝 build-essential。Production image 不含 torch / sentence-transformers
# （僅離線 rerank 評估使用，見 pyproject.toml 的 [rerank] extra）。
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

COPY pyproject.toml ./
RUN pip install --no-cache-dir .

COPY app ./app
COPY sample_docs ./sample_docs
# v1.1 Optimizer 引擎 + demo seeder（供可選的一次性 optimizer-cli profile 使用；
# 不新增常駐 worker。API 服務預設不執行任何 optimizer search）。
COPY evaluation ./evaluation
COPY scripts ./scripts

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
