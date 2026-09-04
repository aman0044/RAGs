# The CPU services: vectorstore, retrieval, ingestion, and the ingestion worker.
#
# One image for all four rather than four near-identical ones: they share
# docrag.core, the layer cache, and a ~500 MB footprint that rebuilds in
# seconds. Compose picks the entrypoint per container. The GPU image is the one
# that costs disk, and there is only one of those.
FROM python:3.13-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.11.0 /uv /bin/uv

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

WORKDIR /app

# Dependency layer: only invalidated when pyproject.toml changes.
COPY pyproject.toml README.md ./
RUN mkdir -p src/docrag && touch src/docrag/__init__.py \
    && uv pip install --system --no-cache ".[api]"

# Source layer.
COPY src ./src
RUN uv pip install --system --no-deps --no-cache -e .

# UID 1000 matches the host user that owns the bind-mounted ./storage.
RUN useradd --uid 1000 --create-home --shell /usr/sbin/nologin app \
    && mkdir -p /data && chown -R app:app /data /app
USER app

# Overridden per service in compose; retrieval is the default so a bare
# `docker run` of this image serves the public read path.
EXPOSE 8000
CMD ["uvicorn", "docrag.retrieval.main:app", "--host", "0.0.0.0", "--port", "8000"]
