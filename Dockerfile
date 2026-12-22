# Multi-stage production build for Quarry DB (non-root runtime, read-only PG default)
FROM node:22-alpine AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    DB_MODE=read \
    QUARRY_NEW_FLOW=1 \
    QUARRY_READ_TRACE=summary \
    QUARRY_INTENT_MODE=shadow \
    WORKSPACE_DIR=/data/workspace

WORKDIR /app
COPY requirements-core.txt requirements-web.txt ./
RUN pip install --no-cache-dir -r requirements-web.txt

COPY config.py ./
COPY agent ./agent
COPY db ./db
COPY safety ./safety
COPY web ./web
COPY scripts ./scripts
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist
COPY frontend/public ./frontend/public

RUN useradd --create-home --uid 10001 quarry \
    && mkdir -p /data/workspace \
    && chown -R quarry:quarry /data/workspace /app
USER quarry

EXPOSE 8078
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8078/api/health', timeout=3)"

CMD ["python", "-u", "-m", "uvicorn", "web.api:app", "--host", "0.0.0.0", "--port", "8078", "--workers", "1"]
