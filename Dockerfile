# A named stage, so Dependabot can update uv.
FROM ghcr.io/astral-sh/uv:0.14.0 AS uv

FROM python:3.15.3-slim-bookworm

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

RUN groupadd --system imsim && useradd --system --gid imsim --home-dir /app imsim

COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
COPY assets ./assets
COPY examples ./examples

# uv is only mounted for this step. The app doesn't need it, so it and its
# download cache stay out of the image. Setting the owner in the same step avoids
# storing every package twice.
RUN --mount=from=uv,source=/uv,target=/bin/uv \
    uv sync --frozen --no-dev --no-python-downloads --no-cache \
    && chown -R imsim:imsim /app

ENV PATH="/app/.venv/bin:$PATH"
ENV IMSIM_HOST=0.0.0.0
ENV IMSIM_PORT=8050

EXPOSE 8050

USER imsim

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8050/health', timeout=3)"

# Starts Gunicorn, and can warn users before the container stops.
CMD ["python", "-m", "imsim.serve"]
