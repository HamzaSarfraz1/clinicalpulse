"""
ClinicalPulse - Streaming Smoke Test

Starts streaming.consumer and streaming.producer as subprocesses and
streams both logs to the console, so you can watch simulated trial
updates flow from Kafka through the champion model into PostgreSQL in
real time.

Usage:
    python -m streaming.test_streaming
    python -m streaming.test_streaming --count 5 --drain-seconds 15
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import threading
import time

import config

config.configure_logging()
logger = logging.getLogger("clinicalpulse.streaming.test_streaming")


def _stream_output(process: subprocess.Popen, label: str) -> None:
    assert process.stdout is not None
    for line in process.stdout:
        logger.info("[%s] %s", label, line.rstrip())


def run(count: int, drain_seconds: float) -> None:
    logger.info("Starting consumer, then producing %d simulated trial update(s)", count)

    consumer = subprocess.Popen(
        [sys.executable, "-m", "streaming.consumer"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    consumer_thread = threading.Thread(target=_stream_output, args=(consumer, "consumer"), daemon=True)
    consumer_thread.start()

    # Give the consumer time to connect and join its group before anything
    # is produced — otherwise, with auto_offset_reset="latest", a brand new
    # consumer group could miss the first messages.
    time.sleep(5)

    producer = subprocess.Popen(
        [sys.executable, "-m", "streaming.producer", "--count", str(count)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    producer_thread = threading.Thread(target=_stream_output, args=(producer, "producer"), daemon=True)
    producer_thread.start()

    producer.wait()
    producer_thread.join(timeout=5)

    logger.info("Producer finished; draining consumer for %.0fs", drain_seconds)
    time.sleep(drain_seconds)

    consumer.terminate()
    try:
        consumer.wait(timeout=5)
    except subprocess.TimeoutExpired:
        consumer.kill()

    logger.info("Done. Check the 'realtime_predictions' table in PostgreSQL for results.")


def main() -> None:
    parser = argparse.ArgumentParser(description="ClinicalPulse streaming smoke test")
    parser.add_argument("--count", type=int, default=5, help="Number of simulated trial updates to produce")
    parser.add_argument(
        "--drain-seconds", type=float, default=15.0, help="Seconds to let the consumer finish after producing stops"
    )
    args = parser.parse_args()
    run(count=args.count, drain_seconds=args.drain_seconds)


if __name__ == "__main__":
    main()
