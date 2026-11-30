FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.14 /uv /usr/local/bin/uv

RUN apt-get update \
    && apt-get install --yes --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-default-groups

RUN useradd --system --no-create-home service && mkdir /data && chown service /data
USER service

ENV SYNTHETIC_PAD_DATABASE=/data/attacks.sqlite3 \
    OPENCV_IO_MAX_IMAGE_PIXELS=16777216 \
    PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"]
CMD ["uvicorn", "synthetic_pad.api:app", "--host", "0.0.0.0", "--port", "8000"]
