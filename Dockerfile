# Multi-stage Dockerfile for CEP Agentic Hybrid RAG System
# All models and components are open-weights, no paid APIs required

# ==================== Build Stage ====================
FROM python:3.11-slim AS builder

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ==================== Runtime Stage ====================
FROM python:3.11-slim AS runtime

# Set working directory
WORKDIR /app

# Create non-root user for security
RUN useradd -m appuser
USER appworkdir

# Install minimal runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /app /app

# Copy application code
COPY . /app

# Set environment defaults
ENV OLLAMA_MODEL=llama3.2
ENV OLLAMA_BASE_URL=http://host.docker.internal:11434
ENV RRF_ALPHA=0.7
ENV MAX_ITERATIONS=3
ENV GOLDEN_DATASET_PATH=datasets/golden_dataset.json

# Expose ports
EXPOSE 8000 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command: start both API and UI
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]\
    && streamlit run app/main.py --server.port 8501 --server.headless true