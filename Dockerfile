# CPU image for the API. Train the models first (see README), then:
#   docker build -t veritas . && docker run -p 8000:8000 veritas
FROM python:3.12-slim

WORKDIR /app
ENV PIP_NO_CACHE_DIR=1 HF_HOME=/app/data/hf PYTHONUNBUFFERED=1

RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install '.[ml]'

COPY models/nli-stage2 ./models/nli-stage2
COPY models/aggregator.pkl models/veritas.json ./models/
# The encoder is downloaded at build time so the container starts offline.
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2')"

# Ad-hoc documents only by default; mount data/raw/scifact and set VERITAS_LOAD_CORPUS=1
# to search the SciFact corpus.
ENV VERITAS_MODEL_DIR=/app/models VERITAS_LOAD_CORPUS=0
EXPOSE 8000
CMD ["uvicorn", "veritas.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
