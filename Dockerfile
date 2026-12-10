
FROM python:3.12-slim

# Runtime dependency required by XGBoost
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first to improve Docker layer caching
COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application source and saved ML models
COPY app/ ./app/
COPY src/ ./src/
COPY mlops/ ./mlops/
COPY guardrails/ ./guardrails/
COPY models/ ./models/

# Copy required data files
COPY data/restaurants.csv ./data/restaurants.csv
COPY data/help_center.json ./data/help_center.json

# Copy the existing ChromaDB vector database
COPY chroma_store/ ./chroma_store/

# Python application configuration
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

# Start FastAPI using Uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
