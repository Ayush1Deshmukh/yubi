# Reproducible runtime: pinned base image + hash-locked wheels, no build step,
# no network access needed after `pip install`.
FROM python:3.12.8-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements.lock .
RUN pip install --require-hashes --no-deps --only-binary=:all: -r requirements.lock

COPY pyproject.toml README.md ./
COPY src ./src
COPY tests ./tests
COPY data ./data

RUN useradd --create-home --uid 10001 engine && mkdir -p /app/out && chown -R engine /app
USER engine

ENTRYPOINT ["python", "-m", "bondengine"]
# Default: full end-to-end demo (sample book -> stress book -> benchmarks), < 1 min.
CMD ["demo", "--out", "/app/out"]
