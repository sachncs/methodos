# syntax=docker/dockerfile:1.7

FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

# Install uv for fast, deterministic dependency resolution
COPY --from=ghcr.io/astral-sh/uv:0.6.5 /uv /usr/local/bin/uv

WORKDIR /app

# Copy dependency manifests first for layer caching
COPY pyproject.toml uv.lock ./

# Install production dependencies (no dev). Opt into asyncpg for Postgres builds.
ARG METHODOS_POSTGRES=0
RUN if [ "$METHODOS_POSTGRES" = "1" ]; then \
      uv sync --frozen --no-dev --no-install-project --extra postgres; \
    else \
      uv sync --frozen --no-dev --no-install-project; \
    fi

# Install methodos itself (non-editable) so its package metadata, which
# `methodos.__version__` reads, exists in the virtual environment.
COPY README.md ./
COPY methodos ./methodos
RUN if [ "$METHODOS_POSTGRES" = "1" ]; then \
      uv sync --frozen --no-dev --no-editable --extra postgres; \
    else \
      uv sync --frozen --no-dev --no-editable; \
    fi

# ---- Runtime stage ----
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    METHODOS_ENV=production \
    PGRAPH_BACKEND=sqlite \
    PGRAPH_HOME=/data

# Create non-root user
RUN groupadd --system --gid 1000 methodos \
    && useradd --system --uid 1000 --gid methodos --create-home methodos \
    && mkdir -p /data \
    && chown -R methodos:methodos /data

# Copy virtual environment from builder
COPY --from=builder --chown=methodos:methodos /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH"

WORKDIR /app
USER methodos

EXPOSE 8000
VOLUME ["/data"]

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health').read()" \
    || exit 1

CMD ["uvicorn", "methodos.service.asgi:app", "--host", "0.0.0.0", "--port", "8000"]
