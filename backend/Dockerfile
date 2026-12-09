FROM python:3.13-slim

# first prevents python from generating bytecode cache
# second makes output appear imidietaly in the logs of container
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /workspace/backend

COPY pyproject.toml ./
COPY src/ ./src/

RUN python -m pip install --no-cache-dir ".[api]"

COPY app/ ./app/

RUN useradd --create-home appuser

USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
