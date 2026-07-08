# syntax=docker/dockerfile:1

# --- build stage: install dependencies into a prefix we can copy ---
FROM python:3.11-slim AS build

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md ./
COPY src ./src

# Install into an isolated prefix so the runtime stage stays slim.
RUN uv pip install --system --prefix=/install .

# --- runtime stage: non-root, minimal ---
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    KOKORO_TRANSPORT=streamable-http \
    PATH="/install/bin:${PATH}" \
    PYTHONPATH="/install/lib/python3.11/site-packages"

# Create an unprivileged user to run the server.
RUN useradd --create-home --uid 10001 kokoro

COPY --from=build /install /install

USER kokoro
WORKDIR /home/kokoro

EXPOSE 8000

# Hit the lightweight health route; the container is unhealthy if it stops responding.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python3 -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4).status == 200 else 1)"

CMD ["python3", "-m", "kokoro.server", "--transport", "streamable-http"]
