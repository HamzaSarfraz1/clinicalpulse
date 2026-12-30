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
│   ├── model_utils.py       # Shared feature engineering / PyTorch model + SHAP wrapper
│   ├── train.py             # Trains XGBoost, CatBoost, and a PyTorch NN; picks a champion
│   ├── predict.py           # Loads the champion model, serves single-trial predictions
├── streaming/
│   ├── producer.py          # Simulates trial updates onto the "trial_updates" Kafka topic
│   ├── consumer.py          # Scores incoming updates and writes realtime_predictions
│   ├── test_streaming.py    # Smoke test: runs producer + consumer together
├── api/
│   ├── main.py               # FastAPI backend: trials, predictions, model performance, stats
├── dashboard/
│   ├── app.py                 # Plotly Dash dashboard (dark theme): 4 pages, backed by the API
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

## Phase 3: Machine Learning

Phase 3 trains three classifiers on the `processed_trials` table from
Phase 2 and predicts, for a given trial, the probability it succeeds plus
the SHAP factors driving that prediction.

**Features**: `phase`, `enrollment_count`, `trial_duration_days`,
`sponsor_class`, `historical_sponsor_success_rate`, `condition_success_rate`,
`enrollment_bucket` (one-hot encoded), `num_locations`.
**Target**: `label` (1 = success, 0 = failure).

### Running it

```bash
python -m ml.train     # loads processed_trials, trains + evaluates + saves all 3 models
python -m ml.predict    # demo: scores one sample trial with the champion model
```

Both read PostgreSQL connection settings from `.env` and write/read their
artifacts under `MODELS_DIR` (default `models/`, gitignored — these are
reproducible training outputs, not source).

### What `ml/train.py` does

1. Loads `processed_trials` from PostgreSQL and splits it 80/20,
   stratified on `label`.
2. **XGBoost** — `XGBClassifier` tuned via `GridSearchCV` (`max_depth`,
   `n_estimators`, `learning_rate`; 5-fold CV, scored on AUC-ROC).
3. **CatBoost** — `CatBoostClassifier` with fixed, reasonable
   hyperparameters (no search requested for this model).
4. **PyTorch NN** — a feedforward network (`128 → ReLU → 64 → ReLU →
   dropout(0.3) → 32 → ReLU → 1 → sigmoid`), trained with the Adam
   optimizer and binary cross-entropy loss for 50 epochs.
5. Evaluates all three on held-out accuracy, F1, AUC-ROC, and confusion
   matrix; saves each model (`joblib` for XGBoost/CatBoost, a state dict
   for the NN, plus its `StandardScaler`).
6. Computes SHAP values for all three (`TreeExplainer` for the gradient-
   boosted models, a wrapped-function `Explainer` for the NN since it
   isn't tree-based), logs the top-3 features behind a few sample
   predictions, and saves each explainer for reuse at inference time.
7. Prints a final accuracy/F1/AUC-ROC comparison table and writes the
   best model (by AUC-ROC, tie-broken on F1) to `models/champion_model.json`.

### What `ml/predict.py` does

Loads whichever model `champion_model.json` names, plus its SHAP
explainer, imputer, and (for the NN) scaler. `predict_trial_outcome(trial)`
takes a single trial as a dict with the 8 feature fields above and returns
the success probability, predicted label, and the top 3 SHAP risk factors
(feature, signed SHAP value, and direction). This is the function the
FastAPI service and Kafka consumer will call in later phases, rather than
loading models themselves.

## Phase 4: Real-Time Streaming (Kafka)

Phase 4 simulates a live feed of trial updates, scores each one with the
Phase 3 champion model as it arrives, and persists the predictions.

### Running it

Bring up the infrastructure (Kafka needs Zookeeper healthy first):

```bash
docker-compose up -d zookeeper kafka postgres
```

Then, from the project root:

```bash
python -m streaming.producer                 # publishes a simulated trial update every 3s, forever
python -m streaming.producer --count 10       # or stop after N messages, for testing

python -m streaming.consumer                  # scores each update and writes to PostgreSQL

python -m streaming.test_streaming            # runs both together and prints the live flow
python -m streaming.test_streaming --count 5 --drain-seconds 15
```

### What it does

- **`streaming/producer.py`** generates one randomly sampled trial update
  every `PRODUCER_INTERVAL_SECONDS` (default 3s) — a fake `trial_id`
  (`SIM-...`, to distinguish simulated streaming records from real
  ClinicalTrials.gov NCT IDs) plus the same 8 features `ml/predict.py`
  expects, each sampled from realistic ranges (phase 1–4, enrollment
  50–5000, etc.) — and publishes it as JSON to the `KAFKA_TOPIC_TRIALS`
  topic (default `trial_updates`), logging each send.
- **`streaming/consumer.py`** subscribes to that topic, and for each
  message: calls `ml.predict.predict_trial_outcome()` to get a success
  probability and the top 3 SHAP risk factors, then inserts the result
  into a `realtime_predictions` PostgreSQL table (`trial_id`, `timestamp`,
  `features` (JSONB), `prediction_probability`, `predicted_outcome`,
  `top_3_risk_factors` (JSONB)) — creating the table on first run — and
  logs the outcome.
- **`streaming/test_streaming.py`** starts the consumer, waits for it to
  join its consumer group, then runs the producer for a fixed number of
  messages, streaming both processes' logs to the console so predictions
  are visible flowing through in real time.

Note: a message sent before the consumer has finished joining its
consumer group (its very first run, or just after a restart) can be
missed, since the consumer reads from `latest` rather than from the
beginning of the topic — this is normal for a real-time feed, not a bug.

A real bug surfaced while testing this phase: the Confluent Kafka image
reads several of its container environment variables as special broker
config, including `KAFKA_PORT` (the deprecated `port` property) — which
collided with this project's own `KAFKA_PORT` (used for the host port
mapping) once it was forwarded in via `env_file: .env`, crash-looping the
container. Fixed by dropping `env_file` from the `kafka` service and
relying only on its explicit `environment:` block.

## Phase 5: FastAPI Backend + Plotly Dash Dashboard

Phase 5 exposes everything built so far — processed trials, the champion
model, and the real-time feed — through a FastAPI backend, and visualizes
it in a dark-themed Plotly Dash dashboard.

### Running it

```bash
python -m api.main          # FastAPI on :8000 (reads CLINICALPULSE_API_PORT)
python -m dashboard.app      # Dash on :8050 (reads DASHBOARD_PORT)
```

Both read PostgreSQL connection settings and `MODELS_DIR` from `.env`, same
as the earlier phases; the dashboard additionally reads
`CLINICALPULSE_API_BASE_URL` to find the API.

### `api/main.py` endpoints

| Endpoint | Returns |
| --- | --- |
| `GET /trials` | Paginated `processed_trials` rows (`page`, `page_size` query params) |
| `GET /trials/{id}/predict` | Champion-model prediction for the trial with NCT ID `{id}` |
| `GET /predictions/realtime` | Last N rows from `realtime_predictions` (default 50) |
| `GET /models/performance` | Accuracy/F1/AUC-ROC/confusion matrix/ROC curve/feature importance for all 3 models, plus the champion's name |
| `GET /stats/overview` | Total trials, overall success rate, success rate by phase, top 10 conditions by volume, top 10 sponsors by success rate |

`/models/performance` required extending `ml/train.py` slightly: the ROC
curve (`fpr`/`tpr`) and a feature-importance score (mean absolute SHAP
value over the test sample — the one methodology that applies equally to
the tree models and the NN, which has no native importances) are now
saved into `champion_model.json` alongside the metrics it already stored.

### `dashboard/app.py` pages

- **Overview** — KPI cards (total trials, predicted successes/failures),
  a success-rate gauge, success rate by phase, and the top-10 conditions
  and sponsors charts, all from `/stats/overview`.
- **Prediction Explorer** — a form for all 8 model features; on submit,
  shows a probability gauge and a SHAP waterfall of the top 3 risk
  factors. This page calls `ml.predict.predict_trial_outcome()` directly
  (in-process) rather than through the API, since it needs to score an
  arbitrary trial that was never stored in `processed_trials` — the
  dashboard is just another Python process able to reuse that function,
  the same way the Kafka consumer does.
- **Real-Time Feed** — a table of the last 50 rows from
  `/predictions/realtime`, auto-refreshing every 5 seconds, with rows
  colored green (predicted success) or red (predicted failure).
- **Model Performance** — a grouped bar chart comparing accuracy/F1/AUC-ROC,
  ROC curves, confusion matrix heatmaps, and feature-importance bars for
  all three models, from `/models/performance`.

Verified end-to-end: every API endpoint was hit live (including the 404
path for an unknown trial ID) against the real `processed_trials`/
`realtime_predictions` tables, and every dashboard render/callback
function was executed directly in Python against the live API and the
champion model. I did not verify the rendered pages visually in a
browser — if anything looks off visually, that's the one thing this
testing pass couldn't catch.
