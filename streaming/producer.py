"""
ClinicalPulse - Kafka Producer

Simulates real-time clinical trial updates: every PRODUCER_INTERVAL_SECONDS,
generates one randomly sampled trial update matching the feature schema
ml/predict.py expects, and publishes it as JSON to the Kafka topic named by
KAFKA_TOPIC_TRIALS (default "trial_updates").

Usage:
    python -m streaming.producer
    python -m streaming.producer --count 10   # stop after N messages, for testing
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from kafka import KafkaProducer
from kafka.errors import KafkaError

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("clinicalpulse.streaming.producer")

KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
KAFKA_TOPIC_TRIALS = os.getenv("KAFKA_TOPIC_TRIALS", "trial_updates")
PRODUCER_INTERVAL_SECONDS = float(os.getenv("PRODUCER_INTERVAL_SECONDS", "3"))

# (bucket label, min enrollment, max enrollment) — mirrors the thresholds
# processing/spark_pipeline.py uses to derive enrollment_bucket.
_SMALL_MAX = 99
_MEDIUM_MAX = 1000


def generate_trial_update() -> Dict[str, Any]:
    """Builds one realistic, randomly sampled trial update."""
    enrollment_count = random.randint(50, 5000)
    if enrollment_count <= _SMALL_MAX:
        bucket = "small"
    elif enrollment_count <= _MEDIUM_MAX:
        bucket = "medium"
    else:
        bucket = "large"

    return {
        "trial_id": f"SIM-{uuid.uuid4().hex[:10].upper()}",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "phase": random.randint(1, 4),
        "enrollment_count": enrollment_count,
        "trial_duration_days": random.randint(30, 2500),
        "sponsor_class": random.randint(0, 6),
        "historical_sponsor_success_rate": round(random.uniform(0.0, 1.0), 3),
        "condition_success_rate": round(random.uniform(0.0, 1.0), 3),
        "enrollment_bucket": bucket,
        "num_locations": random.randint(1, 200),
    }


def build_producer() -> KafkaProducer:
    return KafkaProducer(
        bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        key_serializer=lambda k: k.encode("utf-8") if k else None,
        acks="all",
        retries=5,
    )


def run(max_messages: Optional[int] = None) -> None:
    producer = build_producer()
    logger.info(
        "Connected to Kafka at %s; publishing to topic '%s' every %.1fs",
        KAFKA_BOOTSTRAP_SERVERS,
        KAFKA_TOPIC_TRIALS,
        PRODUCER_INTERVAL_SECONDS,
    )

    sent = 0
    try:
        while max_messages is None or sent < max_messages:
            trial = generate_trial_update()
            try:
                future = producer.send(KAFKA_TOPIC_TRIALS, key=trial["trial_id"], value=trial)
                future.get(timeout=10)
                logger.info("Sent trial update %s at %s", trial["trial_id"], trial["timestamp"])
            except KafkaError:
                logger.exception("Failed to send trial update %s", trial["trial_id"])

            sent += 1
            if max_messages is None or sent < max_messages:
                time.sleep(PRODUCER_INTERVAL_SECONDS)
    except KeyboardInterrupt:
        logger.info("Producer interrupted by user.")
    finally:
        producer.flush()
        producer.close()
        logger.info("Producer closed after sending %d message(s).", sent)


def main() -> None:
    parser = argparse.ArgumentParser(description="ClinicalPulse Kafka producer")
    parser.add_argument("--count", type=int, default=None, help="Stop after N messages (default: run forever)")
    args = parser.parse_args()
    run(max_messages=args.count)


if __name__ == "__main__":
    main()
