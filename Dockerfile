# CareGraph API image.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[serve,qdrant]"

# Run as non-root — no PHI should ever be writable by the app user. The user is a number
# because Kubernetes cannot check `runAsNonRoot` against a name and refuses to start.
RUN useradd --create-home --uid 10001 appuser
USER 10001

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "caregraph.serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
