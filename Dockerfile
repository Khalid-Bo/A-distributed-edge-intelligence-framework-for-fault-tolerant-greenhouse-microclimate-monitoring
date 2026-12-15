FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY micgms micgms
COPY scripts scripts
COPY services services
COPY benchmark benchmark
ENV PYTHONUNBUFFERED=1 MODELS_DIR=/app/models
