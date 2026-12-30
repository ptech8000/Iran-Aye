FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /workspace

COPY services/pipeline /workspace/services/pipeline
COPY apps/api /workspace/apps/api

RUN pip install --upgrade pip && \
    pip install -e /workspace/services/pipeline && \
    pip install -r /workspace/apps/api/requirements.txt && \
    pip install psycopg[binary]

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--app-dir", "/workspace/apps/api", "--host", "0.0.0.0", "--port", "8000"]
