# ClinicalPulse

**Clinical Trial Outcome Intelligence Platform** — predicts whether a
clinical trial will succeed or fail using machine learning, with real-time
streaming of trial updates.

## Tech Stack

Python, PySpark, XGBoost, CatBoost, PyTorch, Scikit-learn, SHAP, Kafka,
FastAPI, PostgreSQL, MongoDB, Docker, Docker Compose, AWS S3, AWS EC2,
GitHub Actions, Plotly Dash, Parquet, DuckDB.

Data source: [ClinicalTrials.gov API v2](https://clinicaltrials.gov/data-api/api).

This project is built incrementally, phase by phase.

## Project Structure

```
clinicalpulse/
├── data/
│   ├── raw/            # Raw exports (gitignored, kept locally/in object storage)
│   ├── processed/      # Cleaned/feature-engineered datasets (gitignored)
├── ingestion/
│   ├── api_collector.py    # Pulls trial data from ClinicalTrials.gov API v2
│   ├── mongodb_store.py    # MongoDB persistence layer
├── processing/
│   ├── spark_pipeline.py   # PySpark cleaning/feature engineering (Phase 2)
├── ml/
│   ├── train.py             # Model training (later phase)
│   ├── predict.py           # Model inference (later phase)
├── streaming/
│   ├── producer.py          # Kafka producer (later phase)
│   ├── consumer.py          # Kafka consumer (later phase)
├── api/
│   ├── main.py               # FastAPI service (later phase)
├── dashboard/
│   ├── app.py                 # Plotly Dash dashboard (later phase)
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
├── .env.example
├── README.md
```

## Phase 1: Project Setup & Data Collection

Phase 1 stands up the local infrastructure (PostgreSQL, MongoDB, Kafka) and
implements the ingestion pipeline that pulls raw trial records from
ClinicalTrials.gov into MongoDB.

### Prerequisites

- Docker and Docker Compose
- Python 3.11+

### Setup

1. Copy the environment template and adjust values if needed:

   ```bash
   cp .env.example .env
   ```

2. Start the infrastructure services:

   ```bash
   docker-compose up -d
   ```

   This starts PostgreSQL, MongoDB, Zookeeper, and Kafka, all on the
   `clinicalpulse_net` bridge network.

3. Create a virtual environment and install dependencies:

   ```bash
   python -m venv venv
   source venv/bin/activate  # venv\Scripts\activate on Windows
   pip install -r requirements.txt
   ```

4. Run the collector (from the project root, so `ingestion` resolves as a
   package):

   ```bash
   python -m ingestion.api_collector
   ```

   Useful flags:

   - `--max-pages N` — stop after N pages (useful for testing).
   - `--dry-run` — fetch from the API without writing to MongoDB.

### What it does

`ingestion/api_collector.py` calls `GET https://clinicaltrials.gov/api/v2/studies`,
requesting `nctId`, `briefTitle`, `overallStatus`, `phase`, `conditions`,
`interventions`, `enrollmentCount`, `startDate`, `completionDate`,
`leadSponsorName`, `sponsorClass`, `studyType`, and `locations` fields, in
batches of up to 1000 records using cursor-based pagination
(`nextPageToken`). Each batch is upserted into the `raw_trials` collection in
MongoDB, keyed by `NCTId`, so re-running the collector is idempotent.

It handles:

- **Rate limiting** — respects `Retry-After` on HTTP 429 responses and backs
  off exponentially, plus a configurable delay between requests.
- **Transient errors** — network errors and HTTP 5xx responses are retried
  with exponential backoff (via `tenacity`); non-retryable HTTP 4xx errors
  stop the run with a clear log message.
- **Partial failures** — a malformed record or a failed batch write is
  logged and skipped rather than aborting the whole collection run.

### Running inside Docker

The `Dockerfile` builds an image that runs the collector by default:

```bash
docker build -t clinicalpulse-app .
docker run --rm --network clinicalpulse-net --env-file .env clinicalpulse-app
```

When running inside the Docker network, set `MONGO_URI` to use host
`mongodb` instead of `localhost` (see comments in `.env.example`).
