FROM node:22-bookworm-slim AS ui
WORKDIR /ui
COPY web/frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY web/frontend/ ./
RUN npm run typecheck && npm run build

FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md MANIFEST.in ./
COPY kb ./kb
COPY src ./src
COPY integrations ./integrations
RUN pip install --no-cache-dir '.[web]'
COPY benchmarks/results.json ./benchmarks/results.json
COPY web/__init__.py web/__init__.py
COPY web/backend ./web/backend
COPY web/demos ./web/demos
COPY --from=ui /ui/dist ./web/frontend/dist
ENV PORT_DATA_DIR=/var/lib/npu-port PORT_SOURCE_ROOT=/projects PYTHONDONTWRITEBYTECODE=1
RUN useradd --uid 10001 --create-home console && mkdir -p /var/lib/npu-port /projects && chown console /var/lib/npu-port
USER console
EXPOSE 8000
CMD ["python","-m","uvicorn","web.backend.app:app","--host","0.0.0.0","--port","8000"]
