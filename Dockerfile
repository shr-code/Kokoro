FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    KOKORO_TRANSPORT=streamable-http

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md ./
COPY src ./src

RUN uv pip install --system ".[dev]"

EXPOSE 8000

CMD ["python3", "-m", "kokoro.server", "--transport", "streamable-http"]
