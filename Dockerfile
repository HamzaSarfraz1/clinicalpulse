# ClinicalPulse application image.
# Used to run ingestion, processing, ML, streaming, and API workloads.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# System dependencies required by data/ML libraries used across phases.
# openjdk-17-jre-headless is required by PySpark (processing/spark_pipeline.py).
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
        openjdk-17-jre-headless \
    && rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
ENV PATH="${JAVA_HOME}/bin:${PATH}"

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Run as a non-root user.
RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app
USER appuser

CMD ["python", "-m", "ingestion.api_collector"]
