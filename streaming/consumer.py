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
from datetime import datetime, timezone

from kafka import KafkaConsumer
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

import config
from ml.predict import predict_trial_outcome

config.configure_logging()
logger = logging.getLogger("clinicalpulse.streaming.consumer")

KAFKA_BOOTSTRAP_SERVERS = config.KAFKA_BOOTSTRAP_SERVERS
KAFKA_TOPIC_TRIALS = config.KAFKA_TOPIC_TRIALS
KAFKA_CONSUMER_GROUP = config.KAFKA_CONSUMER_GROUP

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
    return create_engine(config.postgres_sqlalchemy_url())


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
