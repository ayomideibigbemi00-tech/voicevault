# Stage 1: Build React + TypeScript frontend
FROM node:22-slim AS web-builder
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm install --no-audit --no-fund
COPY frontend ./
RUN npm run build

# Stage 2: Lightweight Python FastAPI runtime (uses Groq/Gemini in hosted mode)
FROM python:3.12-slim
WORKDIR /app

COPY pyproject.toml README.md ./
COPY backend ./backend
RUN pip install --no-cache-dir .

COPY --from=web-builder /web/dist ./frontend/dist

ENV VOICEVAULT_AUTH_REQUIRED=true
ENV VOICEVAULT_DATA_DIR=/app/data
EXPOSE 8770

CMD ["sh", "-c", "uvicorn voicevault.main:app --host 0.0.0.0 --port ${PORT:-8770}"]
