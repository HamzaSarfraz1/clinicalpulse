"""
ClinicalPulse - Centralized Configuration

Single source of truth for every environment-driven setting used across
ingestion, processing, ml, streaming, api, and dashboard. Modules import
from here (`from config import POSTGRES_HOST, ...`) instead of calling
os.getenv directly, so each setting's name, default, and meaning only
need to be found or changed in one place.

Loads .env once, here — importing this module is enough; other modules
no longer need their own load_dotenv() call.
"""

from __future__ import annotations

import logging
import os

from dotenv import load_dotenv

load_dotenv()

# --- Logging ---
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def configure_logging() -> None:
    """Configures the root logger once. Safe to call from every entry point."""
    logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)


# --- ClinicalTrials.gov API (ingestion/api_collector.py) ---
CLINICALTRIALS_API_BASE_URL = os.getenv("CLINICALTRIALS_API_BASE_URL", "https://clinicaltrials.gov/api/v2/studies")
API_PAGE_SIZE = int(os.getenv("API_PAGE_SIZE", "1000"))
API_REQUEST_TIMEOUT = int(os.getenv("API_REQUEST_TIMEOUT", "30"))
API_MAX_RETRIES = int(os.getenv("API_MAX_RETRIES", "5"))
API_REQUEST_DELAY_SECONDS = float(os.getenv("API_REQUEST_DELAY_SECONDS", "0.34"))

# --- MongoDB (ingestion, processing) ---
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = os.getenv("MONGO_DB", "clinicalpulse")
MONGO_COLLECTION_RAW_TRIALS = os.getenv("MONGO_COLLECTION_RAW_TRIALS", "raw_trials")

# --- PostgreSQL (processing, ml.train, streaming.consumer, api) ---
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5432")
POSTGRES_DB = os.getenv("POSTGRES_DB", "clinicalpulse")
POSTGRES_USER = os.getenv("POSTGRES_USER", "clinicalpulse")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "")
POSTGRES_PROCESSED_TABLE = "processed_trials"
POSTGRES_REALTIME_TABLE = "realtime_predictions"


def postgres_sqlalchemy_url() -> str:
    """Builds the psycopg2 SQLAlchemy URL shared by ml.train, streaming.consumer, and api.main."""
    return f"postgresql+psycopg2://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"


# --- PySpark ETL (processing/spark_pipeline.py) ---
SPARK_MASTER = os.getenv("SPARK_MASTER", "local[*]")
SPARK_SHUFFLE_PARTITIONS = os.getenv("SPARK_SHUFFLE_PARTITIONS", "8")
SPARK_MONGO_CONNECTOR_PACKAGE = os.getenv(
    "SPARK_MONGO_CONNECTOR_PACKAGE", "org.mongodb.spark:mongo-spark-connector_2.12:10.3.0"
)
SPARK_POSTGRES_JDBC_PACKAGE = os.getenv("SPARK_POSTGRES_JDBC_PACKAGE", "org.postgresql:postgresql:42.7.3")
PROCESSED_DATA_PATH = os.getenv("PROCESSED_DATA_PATH", "data/processed/trials_processed.parquet")

# --- ML training/inference (ml.train, ml.predict) ---
MODELS_DIR = os.getenv("MODELS_DIR", "models")

# Not env-driven: these affect reproducibility and SHAP compute cost, and
# changing them per-deployment would make runs incomparable, so they're
# centralized here as fixed constants rather than exposed as env vars.
RANDOM_STATE = 42
TEST_SIZE = 0.2
SHAP_BACKGROUND_SIZE = 100
SHAP_SAMPLE_SIZE = 200
NN_EPOCHS = 50
NN_BATCH_SIZE = 32
NN_LEARNING_RATE = 1e-3

# --- Kafka streaming (streaming.producer, streaming.consumer) ---
KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
KAFKA_TOPIC_TRIALS = os.getenv("KAFKA_TOPIC_TRIALS", "trial_updates")
KAFKA_CONSUMER_GROUP = os.getenv("KAFKA_CONSUMER_GROUP", "clinicalpulse-predictors")
PRODUCER_INTERVAL_SECONDS = float(os.getenv("PRODUCER_INTERVAL_SECONDS", "3"))

# --- FastAPI backend (api.main) ---
CLINICALPULSE_API_HOST = os.getenv("CLINICALPULSE_API_HOST", "0.0.0.0")
CLINICALPULSE_API_PORT = int(os.getenv("CLINICALPULSE_API_PORT", "8000"))

# --- Dashboard (dashboard.app) ---
CLINICALPULSE_API_BASE_URL = os.getenv("CLINICALPULSE_API_BASE_URL", "http://localhost:8000")
DASHBOARD_HOST = os.getenv("DASHBOARD_HOST", "0.0.0.0")
DASHBOARD_PORT = int(os.getenv("DASHBOARD_PORT", "8050"))

# --- AWS (setup_aws.sh provisions; processing writes Parquet here in production) ---
AWS_S3_BUCKET = os.getenv("AWS_S3_BUCKET", "")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
