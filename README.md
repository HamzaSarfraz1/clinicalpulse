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
│   ├── spark_pipeline.py   # PySpark cleaning/feature engineering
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
├── Dockerfile.spark          # Spark image for processing/spark_pipeline.py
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

## Phase 2: PySpark ETL Pipeline

Phase 2 turns the raw documents collected in Phase 1 into a model-ready
dataset: `processing/spark_pipeline.py` reads the `raw_trials` MongoDB
collection using the native **MongoDB Spark Connector**, cleans and
standardizes each record, engineers features, and writes the result both
to Parquet (local today, AWS S3 at deployment) and to a PostgreSQL
`processed_trials` table.

### Running it

Locally (requires a JDK — PySpark's own dependency — plus network access to
Maven Central the first time, to resolve the Mongo/Postgres connector jars):

```bash
python -m processing.spark_pipeline
python -m processing.spark_pipeline --limit 5000             # process a subset, for testing
python -m processing.spark_pipeline --output-path data/processed/trials_processed.parquet
python -m processing.spark_pipeline --skip-postgres           # Parquet only, skip the Postgres write
```

Or as its own Docker Compose service, after the infrastructure is up:

```bash
docker-compose up -d mongodb postgres
docker-compose run --rm spark
```

The `spark` service builds from `Dockerfile.spark` and overrides
`MONGO_URI`/`POSTGRES_HOST` to the in-network hostnames (`mongodb`,
`postgres`) rather than the host-side values in `.env`.

### What it does

1. **Read** — loads the `raw_trials` collection via
   `spark.read.format("mongodb")`, against an explicit schema matching the
   real ClinicalTrials.gov API v2 shape: documents are stored as the nested
   `protocolSection` structure returned by the API (e.g. a trial's ID is at
   `protocolSection.identificationModule.nctId`), not flattened — most
   modules/fields are optional, since the API omits them for studies they
   don't apply to (e.g. `phases` for observational studies).
2. **Clean**:
   - Drops trials missing any critical field: `nctId`, `phase`,
     `enrollmentCount`, or `overallStatus`.
   - Standardizes `overallStatus` into a binary `label` — `1` for
     `COMPLETED`, `0` for `TERMINATED`/`WITHDRAWN`/`SUSPENDED` — and drops
     trials with any other status (ongoing/unresolved, no outcome yet).
   - Normalizes `startDate`/`completionDate` (either `YYYY-MM-DD` or
     `YYYY-MM`) to Spark date columns and computes `trial_duration_days`.
   - Standardizes `phase` to a numeric 1–4 scale (`EARLY_PHASE1`/`PHASE1`
     → 1, …, `PHASE4` → 4); trials with no numeric phase (e.g. `NA`) are
     dropped as a missing critical field.
   - Encodes `sponsorClass` as a numeric code (`NIH`, `FED`, `OTHER_GOV`,
     `INDIV`, `INDUSTRY`, `NETWORK`, `OTHER`); unrecognized/missing values
     fall back to `OTHER` rather than being dropped, since sponsor class
     isn't a critical field.
   - Extracts `primary_condition` (first entry of the `conditions` array)
     and counts (`num_conditions`, `num_interventions`, `num_locations`,
     `num_countries`).
3. **Engineer features**:
   - `historical_sponsor_success_rate` / `condition_success_rate` — each
     trial's own outcome is excluded from its sponsor's/condition's rate
     (leave-one-out), so the feature doesn't trivially encode the label
     it's meant to help predict. Sponsors/conditions with only one trial
     in the dataset get a neutral `0.5` prior.
   - `enrollment_bucket` — `small` (<100), `medium` (100–1000), `large`
     (>1000).
4. **Save** — writes to Parquet at `PROCESSED_DATA_PATH` (default
   `data/processed/trials_processed.parquet`) and to the PostgreSQL
   `processed_trials` table (both overwritten on each run, since this is a
   reproducible derived dataset, not a source of truth).

Each stage logs how many trials went in and came out — critical-field
drops, status-resolution drops, phase-standardization drops, and the final
counts saved to Parquet and PostgreSQL.
