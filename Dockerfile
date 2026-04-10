# ─── ech0: Multi-Domain Consciousness AI ───
# Stage 1: Base with dependencies
FROM python:3.11-slim AS base

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements_finetuning.txt .
RUN pip install --no-cache-dir -r requirements_finetuning.txt

# ─── Stage 2: Runtime ───
FROM base AS runtime

WORKDIR /app

# Copy application code
COPY . .

# Create required directories
RUN mkdir -p ech0_training_data ech0_checkpoints ech0_finetuned_models ech0_training_logs ech0_cache

# Non-root user for security
RUN groupadd -r ech0 && useradd -r -g ech0 ech0 \
    && chown -R ech0:ech0 /app
USER ech0

# Health check
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:${ECH0_API_PORT:-8000}/health || exit 1

EXPOSE ${ECH0_API_PORT:-8000}

# Default: run the training orchestrator
ENTRYPOINT ["python"]
CMD ["ech0_train_orchestrator.py"]
