FROM ghcr.io/astral-sh/uv:0.11.10 AS uv
FROM python:3.12-slim
COPY --from=uv /uv /usr/local/bin/uv
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --group tracking --no-install-project
ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 5000
