# Job Prep Agent - container image
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf-cache \
    HF_HUB_OFFLINE=1

WORKDIR /app

# CPU-only torch first (avoids pulling multi-GB CUDA wheels)
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

COPY requirements.txt .
RUN pip install -r requirements.txt

# Bake the embedding model into the image so the app works offline
RUN HF_HUB_OFFLINE=0 python -c "from sentence_transformers import SentenceTransformer; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')" \
 && chmod -R a+rX /opt/hf-cache

COPY . .

# Runtime state lives in mounted volumes (see docker-compose.yml)
RUN mkdir -p /app/data /app/vectorstore

# Interactive CLI: run with `docker compose run --rm app`
CMD ["python", "main.py"]