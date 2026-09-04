# The colpali service. The only heavy image in the stack, and the only one
# that loads a model.
#
# No CUDA base image: torch's cu130 wheels bundle the entire userspace CUDA stack
# (cublas, cudnn, nccl, ...) as pip packages, and the NVIDIA container toolkit
# injects the driver at runtime. That drops several GB of duplicated toolkit and
# removes the need to match a base-image CUDA tag to this host.
#
# Host is aarch64 / GB10 (sm_121) / CUDA 13.0. torch 2.11.0+cu130 publishes a
# cp313-manylinux_2_28_aarch64 wheel; bookworm is glibc 2.36, so it is compatible.
FROM python:3.13-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.11.0 /uv /bin/uv

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    HF_HOME=/hf \
    HF_HUB_OFFLINE=1

WORKDIR /app

# torch first, pinned to the cu130 index. Installing it separately (rather than
# letting the resolver pick from PyPI) is what guarantees the CUDA 13 build.
RUN uv pip install --system --no-cache \
    --index-url https://download.pytorch.org/whl/cu130 \
    torch==2.11.0 torchvision==0.26.0

COPY pyproject.toml README.md ./
RUN mkdir -p src/docrag && touch src/docrag/__init__.py \
    && uv pip install --system --no-cache ".[gpu]"

COPY src ./src
RUN uv pip install --system --no-cache --no-deps -e .

RUN useradd --uid 1000 --create-home --shell /usr/sbin/nologin app \
    && mkdir -p /hf && chown -R app:app /app
USER app

EXPOSE 8001
# Single worker: one CUDA context, and the model serialises on an asyncio lock
# anyway. More uvicorn workers would mean more copies of a 6 GB model.
CMD ["uvicorn", "docrag.colpali.main:app", "--host", "0.0.0.0", "--port", "8001", "--workers", "1"]
