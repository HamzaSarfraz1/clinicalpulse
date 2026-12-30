# ClinicalPulse

**Clinical Trial Outcome Intelligence Platform** — predicts whether a
clinical trial will succeed or fail, explains *why* using SHAP, and
scores trial updates in real time as they arrive.

## Overview & Motivation

Clinical trials fail often, late, and expensively — a trial can run for
years and consume a sponsor's budget before it's terminated or
withdrawn. Most of the information that correlates with that outcome
(phase, enrollment size, sponsor track record, how the target condition
has historically performed in trials, geographic reach) is knowable at
or near the trial's start. ClinicalPulse exists to test whether that's
true: it pulls real trial records from ClinicalTrials.gov, engineers
features from them, trains and compares three different model families
on the same prediction task, and makes the result queryable and
explainable — not just "likely to succeed," but *which factors are
driving that specific prediction*, via SHAP.

The real-time piece exists for the same reason trial data is useful at
all: a sponsor doesn't just want a one-time report, they want to know as
soon as a trial's parameters change (enrollment stalls, a site drops
out) whether its risk profile changed with it. The Kafka pipeline
simulates that: a stream of trial updates, scored as they arrive, with
results available immediately via the dashboard's Real-Time Feed.

This project was built incrementally, one phase at a time, each phase
tested against real data (the real ClinicalTrials.gov API, a real local
Kafka broker, a real trained model) before moving to the next — several
real bugs surfaced and were fixed this way (see the phase notes below
and in the Git history), rather than only during a final integration
pass.

## Architecture

```
┌──────────────────────────┐
│ ClinicalTrials.gov API v2 │
└─────────────┬─────────────┘
              │ ingestion/api_collector.py  (paginated, rate-limited)
              ▼
┌──────────────────────────┐
│ MongoDB — raw_trials       │  (raw, nested API documents)
└─────────────┬─────────────┘
              │ processing/spark_pipeline.py  (PySpark + Mongo Spark Connector)
              │ clean → label → engineer features
              ▼
┌──────────────────────────┐        ┌───────────────────────────┐
│ PostgreSQL — processed_trials│ ──► │ Parquet (local / S3)        │
└─────────────┬─────────────┘        └───────────────────────────┘
              │ ml/train.py
              ▼
┌─────────────────────────────────────────────────────┐
│ models/ — XGBoost · CatBoost · PyTorch NN · SHAP        │
│           champion_model.json (best model by AUC-ROC)    │
└─────────────┬─────────────────────────────────────────┘
              │ ml/predict.py  (predict_trial_outcome)
              │
   ┌──────────┼──────────────────────────────┐
   ▼                                           ▼
┌───────────────────┐                 ┌─────────────────────┐
│ FastAPI (api/main.py)│◄───HTTP──────►│ Dash (dashboard/app.py)│
└─────────┬───────────┘                 └─────────────────────┘
          ▲
          │ reads/writes realtime_predictions
          │
┌───────────────────────┐  trial_updates   ┌─────────────────────────┐
│ streaming/producer.py   │ ───► Kafka ───► │ streaming/consumer.py     │
│ (simulated trial feed)  │                  │ (scores + persists)       │
└───────────────────────┘                  └─────────────────────────┘
```

Everything above the dashboard/API layer is batch (ingestion → ETL →
training, run on demand); everything below it is streaming (continuous,
real time). Both land in the same PostgreSQL database and the same
champion model, which is what lets the dashboard show a unified view of
historical trials and live predictions side by side.

## Tech Stack

| Component | Role |
| --- | --- |
| **Python** | The implementation language throughout. |
| **MongoDB** | Stores raw ClinicalTrials.gov API documents as-is (nested, schema-flexible) before cleaning. |
| **PySpark** | Batch ETL: reads MongoDB via the native Mongo Spark Connector, cleans/labels/engineers features at scale. |
| **PostgreSQL** | The structured store for processed trials, real-time predictions, and model metrics — what the API/dashboard actually query. |
| **XGBoost / CatBoost** | Two gradient-boosted tree models, trained on the same features for comparison. |
| **PyTorch** | A feedforward neural network, trained and compared the same way. |
| **Scikit-learn** | Train/test splitting, preprocessing (imputation, scaling), and evaluation metrics. |
| **SHAP** | Explains every prediction from all three model types with a consistent "top contributing features" output. |
| **Kafka + Zookeeper** | The real-time transport: simulated trial updates flow through a `trial_updates` topic to a scoring consumer. |
| **FastAPI** | The backend serving trial data, predictions, and model metrics over HTTP. |
| **Plotly Dash** | The dark-themed interactive dashboard consuming that API. |
| **Docker / Docker Compose** | Runs the whole infrastructure stack (and, in production, the API) as containers. |
| **AWS S3** | Storage target for the Parquet output in production (`setup_aws.sh` provisions the bucket). |
| **AWS EC2** | Where the production stack actually runs. |
| **GitHub Actions** | CI/CD: deploys to EC2 automatically on every push to `main`. |
| **Parquet** | The ETL's columnar output format — portable, and what gets written to S3. |
| **DuckDB** | Ad-hoc local querying of the Parquet output without spinning up Spark again. |

Data source: [ClinicalTrials.gov API v2](https://clinicaltrials.gov/data-api/api).

## Project Structure

```
clinicalpulse/
├── data/
│   ├── raw/                    # Raw exports (gitignored, kept locally/in object storage)
│   ├── processed/              # Cleaned/feature-engineered datasets (gitignored)
├── models/                     # Trained models + metrics (gitignored, generated by ml/train.py)
├── ingestion/
│   ├── api_collector.py        # Pulls trial data from ClinicalTrials.gov API v2
│   ├── mongodb_store.py        # MongoDB persistence layer
├── processing/
│   ├── spark_pipeline.py       # PySpark cleaning/feature engineering
├── ml/
│   ├── model_utils.py          # Shared feature engineering / PyTorch model + SHAP wrapper
│   ├── train.py                # Trains XGBoost, CatBoost, and a PyTorch NN; picks a champion
│   ├── predict.py              # Loads the champion model, serves single-trial predictions
├── streaming/
│   ├── producer.py             # Simulates trial updates onto the "trial_updates" Kafka topic
│   ├── consumer.py             # Scores incoming updates and writes realtime_predictions
│   ├── test_streaming.py       # Smoke test: runs producer + consumer together
├── api/
│   ├── main.py                 # FastAPI backend: trials, predictions, model performance, stats
├── dashboard/
│   ├── app.py                  # Plotly Dash dashboard (dark theme): 4 pages, backed by the API
├── .github/workflows/
│   ├── deploy.yml              # Deploys to EC2 over SSH on every push to main
├── docker-compose.yml          # Full stack: Postgres, MongoDB, Kafka/Zookeeper, Spark, API
├── Dockerfile                  # Ingestion/processing/ML/streaming workloads
├── Dockerfile.spark            # Spark image for processing/spark_pipeline.py
├── Dockerfile.api              # Production image for api/main.py
├── setup_aws.sh                # Provisions the S3 bucket + IAM role/instance profile
├── requirements.txt
├── .env.example
├── README.md
```

## Setup — Local Development

### Prerequisites

- Docker and Docker Compose
- Python 3.11+ (a JDK is also needed to run PySpark locally, outside Docker)

### 1. Configure environment

```bash
cp .env.example .env
```

### 2. Start the infrastructure

```bash
docker compose up -d postgres mongodb zookeeper kafka
```

### 3. Install Python dependencies

```bash
python -m venv venv
source venv/bin/activate          # venv\Scripts\activate on Windows
pip install -r requirements.txt
```

### 4. Run the pipeline, in order

```bash
# Ingest raw trials from ClinicalTrials.gov into MongoDB
python -m ingestion.api_collector --max-pages 5       # --max-pages limits it for a quick test

# Clean, label, and engineer features into PostgreSQL (needs a JDK; or
# run it as a Docker service instead — see below)
python -m processing.spark_pipeline

# Train XGBoost, CatBoost, and a PyTorch NN; select the champion
python -m ml.train

# Try a prediction against the champion model
python -m ml.predict
```

Prefer not to install a JDK locally? Run the ETL step as its own Docker
Compose service instead, which builds from `Dockerfile.spark`:

```bash
docker compose up -d mongodb postgres
docker compose run --rm spark
```

### 5. Run the API and dashboard

```bash
python -m api.main            # FastAPI on :8000 — docs at /docs
python -m dashboard.app       # Dash on :8050
```

### 6. Try the real-time streaming demo

```bash
python -m streaming.test_streaming --count 5 --drain-seconds 15
```

This starts the consumer, waits for it to join its Kafka consumer group,
publishes 5 simulated trial updates, and prints predictions as they're
scored — or run `streaming.producer` and `streaming.consumer` separately
to leave it running continuously and watch the dashboard's Real-Time
Feed tab update.

## Setup — AWS Deployment

### 1. Provision AWS resources

From a machine with the AWS CLI configured (`aws configure`):

```bash
S3_BUCKET_NAME=clinicalpulse-trials-<something-unique> ./setup_aws.sh
```

This creates the S3 bucket (encrypted, public access blocked), an IAM
policy scoped to just that bucket, an IAM role trusted by EC2, and an
instance profile — then writes `AWS_S3_BUCKET`/`AWS_REGION` into `.env`.
It's idempotent (safe to re-run) and provisions real, billable AWS
resources, so it's meant to be run deliberately by you, not automatically.

### 2. Launch an EC2 instance

- Attach the instance profile `setup_aws.sh` created (`clinicalpulse-ec2-profile`
  by default), so the instance can read/write the S3 bucket without any
  static credentials.
- Install Docker + the Docker Compose plugin on it.
- Clone this repo onto it, copy `.env.example` to `.env` and fill in real
  values (database passwords, the AWS values from step 1).
- **Populate `models/`** — it's gitignored, so a fresh clone won't have
  it. Either run `python -m ml.train` once on the instance against a
  populated `processed_trials` table, or `scp` your local `models/`
  directory over. `api/main.py` won't serve predictions without it.
- Generate an SSH key pair for GitHub Actions to deploy with, and
  authorize its public key on the instance (`~/.ssh/authorized_keys`).

### 3. Configure GitHub Actions secrets

In the repo's Settings → Secrets and variables → Actions, add:

| Secret | Value |
| --- | --- |
| `EC2_HOST` | The instance's public IP or DNS name |
| `EC2_USER` | SSH user (e.g. `ubuntu`) |
| `EC2_SSH_PRIVATE_KEY` | The private half of the key pair from step 2 |
| `EC2_APP_DIR` | Absolute path to the cloned repo on the instance |

### 4. Deploy

Push to `main`. `.github/workflows/deploy.yml` SSHs into the instance,
pulls the latest code (`git fetch && git reset --hard origin/main`),
rebuilds the `api` image, runs `docker compose up -d`, and polls
`http://localhost:8000/health` for up to a minute — failing the whole
job if the API doesn't come back up healthy, with the container logs
attached to the failure.

**Known limitation**: the dashboard isn't containerized or included in
production `docker-compose.yml` yet — only the API is. Running it in
production (e.g. behind its own container, or a reverse proxy in front
of both services with TLS) is a reasonable next step this project
hasn't done.

## Model Performance

Trained on 1,269 processed trials (80/20 stratified split), evaluated on
the held-out 20%:

| Model | Accuracy | F1 | AUC-ROC |
| --- | --- | --- | --- |
| XGBoost | 0.866 | 0.922 | 0.820 |
| **CatBoost (champion)** | **0.862** | **0.920** | **0.843** |
| PyTorch NN | 0.803 | 0.888 | 0.711 |

CatBoost was selected automatically (highest AUC-ROC) by `ml/train.py`
and is what `ml/predict.py`, the API, and the dashboard currently serve.
Across all three models, the SHAP-derived feature importances
consistently rank `enrollment_count`, `trial_duration_days`, and
`historical_sponsor_success_rate` as the strongest predictors — see the
dashboard's Model Performance page for the full ROC curves, confusion
matrices, and per-model feature importance charts, or `GET
/models/performance` for the raw numbers.

These numbers will shift as more trials are ingested — re-run `python -m
ml.train` after a larger `python -m ingestion.api_collector` run to
retrain on more data.

## How Kafka Streaming Works

1. **`streaming/producer.py`** generates one randomly sampled simulated
   trial update every `PRODUCER_INTERVAL_SECONDS` (default 3s) — a fake
   `trial_id` (`SIM-...`, to distinguish it from real NCT IDs) plus the
   8 features the model expects, each sampled from realistic ranges
   (phase 1–4, enrollment 50–5000, etc.) — and publishes it as JSON to
   the `trial_updates` Kafka topic.
2. **`streaming/consumer.py`** subscribes to that topic as part of the
   `clinicalpulse-predictors` consumer group. For each message, it calls
   `ml.predict.predict_trial_outcome()` — the exact same function
   `api/main.py`'s `/trials/{id}/predict` endpoint uses — to get a
   success probability and the top 3 SHAP risk factors, then inserts the
   result into a `realtime_predictions` PostgreSQL table (`trial_id`,
   `timestamp`, `features` as JSONB, `prediction_probability`,
   `predicted_outcome`, `top_3_risk_factors` as JSONB).
3. **`api/main.py`**'s `GET /predictions/realtime` serves the latest rows
   from that table, and **`dashboard/app.py`**'s Real-Time Feed page
   polls it every 5 seconds, coloring each row green (predicted success)
   or red (predicted failure).

A new consumer group reads from `latest`, not from the start of the
topic — so a message published before the consumer finishes joining its
group (right after startup) can be missed. That's expected behavior for
a live feed, not a bug: `streaming/test_streaming.py` accounts for it by
waiting for the consumer to join before starting the producer.

Two real bugs were found and fixed while building and testing this
pipeline (both while running it against a real local Kafka broker, not
just reading the code):

- The Confluent Kafka Docker image reads `KAFKA_PORT` as a special,
  deprecated broker config property and aborts if it's set — which
  collided with this project's own `KAFKA_PORT` (used for host port
  mapping) once `env_file: .env` forwarded it into the container,
  crash-looping it. Fixed by dropping `env_file` from the `kafka`
  service.
- The real ClinicalTrials.gov API returns deeply nested documents
  (`protocolSection.identificationModule.nctId`, etc.), not the flat,
  array-wrapped shape the `fields` query parameter's name suggested —
  this broke the ingestion collector's NCT-ID extraction and the ETL's
  Mongo schema until both were corrected against real API responses.

## API Reference (`api/main.py`)

| Endpoint | Returns |
| --- | --- |
| `GET /health` | Liveness check (used by the Docker `HEALTHCHECK` and the deploy workflow) |
| `GET /trials` | Paginated `processed_trials` rows (`page`, `page_size` query params) |
| `GET /trials/{id}/predict` | Champion-model prediction for the trial with NCT ID `{id}` |
| `GET /predictions/realtime` | Last N rows from `realtime_predictions` (default 50) |
| `GET /models/performance` | Accuracy/F1/AUC-ROC/confusion matrix/ROC curve/feature importance for all 3 models, plus the champion's name |
| `GET /stats/overview` | Total trials, overall success rate, success rate by phase, top 10 conditions by volume, top 10 sponsors by success rate |

Interactive docs are served at `/docs` once the API is running.

## Dashboard (`dashboard/app.py`)

Four pages, all dark-themed (Bootstrap's CYBORG theme):

- **Overview** — KPI cards, a success-rate gauge, success rate by phase,
  and top-10 conditions/sponsors charts, all from `/stats/overview`.
- **Prediction Explorer** — a form for all 8 model features; on submit,
  shows a probability gauge and a SHAP waterfall of the top 3 risk
  factors. Calls `ml.predict.predict_trial_outcome()` directly
  in-process rather than through the API, since it scores arbitrary
  trials that were never stored in `processed_trials`.
- **Real-Time Feed** — an auto-refreshing (5s) table of the last 50 rows
  from `/predictions/realtime`, colored green/red by predicted outcome.
- **Model Performance** — accuracy/F1/AUC-ROC comparison, ROC curves,
  confusion matrices, and feature-importance bars for all three models.

## Screenshots

_Add screenshots here once you have the dashboard running
(`python -m dashboard.app`, then open `http://localhost:8050`)._

- Overview page: `docs/screenshots/overview.png`
- Prediction Explorer: `docs/screenshots/prediction-explorer.png`
- Real-Time Feed: `docs/screenshots/realtime-feed.png`
- Model Performance: `docs/screenshots/model-performance.png`
