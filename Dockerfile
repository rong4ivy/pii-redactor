# PII redactor service (encoder backend, CPU). The model is mounted, not baked in:
#   docker run -p 8000:8000 -v $PWD/models/encoder:/models/encoder pii-redactor
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    REDACTOR_MODEL=/models/encoder HF_HUB_OFFLINE=1
WORKDIR /app
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[serve,encoder]"
RUN useradd --system --uid 10001 redactor
USER redactor
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "redactor.api:app_from_env", "--factory", "--host", "0.0.0.0", "--port", "8000"]
