# ============================================================
# Dockerfile — MLOps Rolling Mean Signal Generator
# Base image: python:3.9-slim (as specified in task)
# ============================================================

FROM python:3.9-slim

# Metadata labels
LABEL maintainer="mlops-task"
LABEL description="MLOps Batch Job: Rolling Mean Signal Generator"
LABEL version="v1"

# Set working directory inside the container
WORKDIR /app

# ---- Install Python dependencies ----
# Copy requirements first for Docker layer caching
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# ---- Copy application files ----
COPY run.py        ./
COPY config.yaml   ./
COPY data.csv      ./

# ---- Run the batch job ----
# No hard-coded paths — all paths come from CLI args
# Output files (metrics.json, run.log) are written inside /app
CMD ["python", "run.py", \
     "--input",    "data.csv", \
     "--config",   "config.yaml", \
     "--output",   "metrics.json", \
     "--log-file", "run.log"]
