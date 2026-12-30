"""
ClinicalPulse - Kafka Consumer

Subscribes to the Kafka topic named by KAFKA_TOPIC_TRIALS (default
"trial_updates"), scores each incoming trial update with the champion
model (via ml.predict.predict_trial_outcome), and persists the result to
the "realtime_predictions" PostgreSQL table.

Usage:
    python -m streaming.consumer
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone

from dotenv import load_dotenv
from kafka import KafkaConsumer
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from ml.predict import predict_trial_outcome

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("clinicalpulse.streaming.consumer")

KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
KAFKA_TOPIC_TRIALS = os.getenv("KAFKA_TOPIC_TRIALS", "trial_updates")
KAFKA_CONSUMER_GROUP = os.getenv("KAFKA_CONSUMER_GROUP", "clinicalpulse-predictors")

POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5432")
POSTGRES_DB = os.getenv("POSTGRES_DB", "clinicalpulse")
POSTGRES_USER = os.getenv("POSTGRES_USER", "clinicalpulse")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "")

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS realtime_predictions (
    id SERIAL PRIMARY KEY,
    trial_id VARCHAR(64) NOT NULL,
    timestamp TIMESTAMPTZ NOT NULL,
    features JSONB NOT NULL,
    prediction_probability DOUBLE PRECISION NOT NULL,
    predicted_outcome INTEGER NOT NULL,
    top_3_risk_factors JSONB NOT NULL
)
"""

INSERT_SQL = """
INSERT INTO realtime_predictions
    (trial_id, timestamp, features, prediction_probability, predicted_outcome, top_3_risk_factors)
VALUES
    (:trial_id, :timestamp, :features, :prediction_probability, :predicted_outcome, :top_3_risk_factors)
"""


def build_engine() -> Engine:
    return create_engine(
        f"postgresql+psycopg2://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
    )


def ensure_table(engine: Engine) -> None:
    with engine.begin() as conn:
        conn.execute(text(CREATE_TABLE_SQL))


def build_consumer() -> KafkaConsumer:
    return KafkaConsumer(
        KAFKA_TOPIC_TRIALS,
        bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
        group_id=KAFKA_CONSUMER_GROUP,
        value_deserializer=lambda v: json.loads(v.decode("utf-8")),
        key_deserializer=lambda k: k.decode("utf-8") if k else None,
        auto_offset_reset="latest",
        enable_auto_commit=True,
    )


def process_message(trial: dict, engine: Engine) -> None:
    """Scores one trial update and persists the prediction."""
    trial_id = trial.get("trial_id", "UNKNOWN")
    result = predict_trial_outcome(trial)

    with engine.begin() as conn:
        conn.execute(
            text(INSERT_SQL),
            {
                "trial_id": trial_id,
                "timestamp": trial.get("timestamp", datetime.now(timezone.utc).isoformat()),
                "features": json.dumps(trial),
                "prediction_probability": result["success_probability"],
                "predicted_outcome": result["predicted_label"],
                "top_3_risk_factors": json.dumps(result["top_risk_factors"]),
            },
        )

    logger.info(
        "[%s] model=%s probability=%.4f outcome=%d top_risk_factors=%s",
        trial_id,
        result["model"],
        result["success_probability"],
        result["predicted_label"],
        result["top_risk_factors"],
    )


def run() -> None:
    engine = build_engine()
    ensure_table(engine)

    consumer = build_consumer()
    logger.info(
        "Connected to Kafka at %s; subscribed to topic '%s' (group '%s')",
        KAFKA_BOOTSTRAP_SERVERS,
        KAFKA_TOPIC_TRIALS,
        KAFKA_CONSUMER_GROUP,
    )

    try:
        for message in consumer:
            try:
                process_message(message.value, engine)
            except Exception:
                logger.exception("Failed to process message at offset %d", message.offset)
    except KeyboardInterrupt:
        logger.info("Consumer interrupted by user.")
    finally:
        consumer.close()


def main() -> None:
    run()


if __name__ == "__main__":
    main()
