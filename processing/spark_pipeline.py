"""
ClinicalPulse - PySpark Processing Pipeline

Reads raw trial documents from the MongoDB "raw_trials" collection, cleans
and normalizes them, engineers model-ready features, derives a binary
success/failure label from each trial's overall status, and writes the
result to Parquet in data/processed/ for model training (see ml/train.py).

Label definition:
    success (1): overallStatus == "COMPLETED"
    failure (0): overallStatus in {"TERMINATED", "WITHDRAWN", "SUSPENDED"}
    excluded:    all other statuses (e.g. "RECRUITING", "UNKNOWN") represent
                 trials with no final outcome yet and are dropped from the
                 training-ready dataset.

Usage:
    python -m processing.spark_pipeline
    python -m processing.spark_pipeline --limit 5000
    python -m processing.spark_pipeline --output-path data/processed/trials_processed.parquet
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
)

from ingestion.mongodb_store import MongoDBStore

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("clinicalpulse.processing.spark_pipeline")

# --- Configuration (env-driven, sensible defaults for local dev) ---
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = os.getenv("MONGO_DB", "clinicalpulse")
MONGO_COLLECTION_RAW_TRIALS = os.getenv("MONGO_COLLECTION_RAW_TRIALS", "raw_trials")
SPARK_MASTER = os.getenv("SPARK_MASTER", "local[*]")
DEFAULT_OUTPUT_PATH = os.getenv("PROCESSED_DATA_PATH", "data/processed/trials_processed.parquet")

SUCCESS_STATUSES = {"COMPLETED"}
FAILURE_STATUSES = {"TERMINATED", "WITHDRAWN", "SUSPENDED"}

# Flattened records loaded from MongoDB are built into the Spark DataFrame
# with this explicit schema rather than relying on type inference.
RAW_RECORD_SCHEMA = StructType(
    [
        StructField("nct_id", StringType(), nullable=False),
        StructField("brief_title", StringType(), nullable=True),
        StructField("overall_status", StringType(), nullable=True),
        StructField("phase", StringType(), nullable=True),
        StructField("num_conditions", IntegerType(), nullable=True),
        StructField("num_interventions", IntegerType(), nullable=True),
        StructField("enrollment_count", LongType(), nullable=True),
        StructField("start_date", StringType(), nullable=True),
        StructField("completion_date", StringType(), nullable=True),
        StructField("lead_sponsor_name", StringType(), nullable=True),
        StructField("sponsor_class", StringType(), nullable=True),
        StructField("study_type", StringType(), nullable=True),
        StructField("num_locations", IntegerType(), nullable=True),
        StructField("num_countries", IntegerType(), nullable=True),
    ]
)


def _first(value: Any) -> Optional[Any]:
    """Returns the first element of a list-valued field, or the scalar itself."""
    if isinstance(value, list):
        return value[0] if value else None
    return value


def _as_list(value: Any) -> List[Any]:
    """Normalizes a raw field into a list, dropping empty/None entries."""
    if value is None:
        return []
    if isinstance(value, list):
        return [v for v in value if v not in (None, "")]
    return [value]


def _parse_int(value: Any) -> Optional[int]:
    try:
        return int(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


def flatten_record(raw: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Converts one raw MongoDB trial document into a flat record ready to load
    into a Spark DataFrame.

    Returns None for records missing a required field (nct_id or
    overall_status) so the caller can skip and count them instead of
    failing the whole run on one malformed document.
    """
    nct_id = _first(raw.get("NCTId"))
    overall_status = _first(raw.get("OverallStatus"))

    if not nct_id or not overall_status:
        logger.warning("Skipping record with missing NCTId/OverallStatus: _id=%s", raw.get("_id"))
        return None

    return {
        "nct_id": str(nct_id),
        "brief_title": _first(raw.get("BriefTitle")),
        "overall_status": str(overall_status).upper(),
        "phase": _first(raw.get("Phase")) or "NOT_APPLICABLE",
        "num_conditions": len(_as_list(raw.get("Condition"))),
        "num_interventions": len(_as_list(raw.get("InterventionName"))),
        "enrollment_count": _parse_int(_first(raw.get("EnrollmentCount"))),
        "start_date": _first(raw.get("StartDate")),
        "completion_date": _first(raw.get("CompletionDate")),
        "lead_sponsor_name": _first(raw.get("LeadSponsorName")),
        "sponsor_class": _first(raw.get("LeadSponsorClass")) or "UNKNOWN",
        "study_type": _first(raw.get("StudyType")) or "UNKNOWN",
        "num_locations": len(_as_list(raw.get("LocationFacility"))),
        "num_countries": len(set(_as_list(raw.get("LocationCountry")))),
    }


def load_raw_records(limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Fetches raw trial documents from MongoDB and flattens them for Spark."""
    with MongoDBStore(uri=MONGO_URI, db_name=MONGO_DB, collection_name=MONGO_COLLECTION_RAW_TRIALS) as store:
        raw_documents = store.find_all(limit=limit)

    logger.info(
        "Loaded %d raw documents from MongoDB collection '%s'",
        len(raw_documents),
        MONGO_COLLECTION_RAW_TRIALS,
    )

    flattened: List[Dict[str, Any]] = []
    skipped = 0
    for raw in raw_documents:
        record = flatten_record(raw)
        if record is None:
            skipped += 1
            continue
        flattened.append(record)

    logger.info("Flattened %d records (skipped %d malformed records)", len(flattened), skipped)
    return flattened


def build_dataframe(spark: SparkSession, records: List[Dict[str, Any]]) -> DataFrame:
    """Builds a Spark DataFrame from flattened records using an explicit schema."""
    rows = [tuple(record[field.name] for field in RAW_RECORD_SCHEMA.fields) for record in records]
    return spark.createDataFrame(rows, schema=RAW_RECORD_SCHEMA)


def engineer_features(df: DataFrame) -> DataFrame:
    """Parses dates, derives engineered features, and assigns the outcome label."""
    # StartDate/CompletionDate from the API may be "YYYY-MM-DD" or the
    # coarser "YYYY-MM" — try the full format first, then fall back.
    df = df.withColumn(
        "start_date_parsed",
        F.coalesce(F.to_date("start_date", "yyyy-MM-dd"), F.to_date("start_date", "yyyy-MM")),
    ).withColumn(
        "completion_date_parsed",
        F.coalesce(F.to_date("completion_date", "yyyy-MM-dd"), F.to_date("completion_date", "yyyy-MM")),
    )

    df = df.withColumn(
        "trial_duration_days", F.datediff("completion_date_parsed", "start_date_parsed")
    ).withColumn("start_year", F.year("start_date_parsed"))

    df = df.withColumn(
        "label",
        F.when(F.col("overall_status").isin(*SUCCESS_STATUSES), F.lit(1))
        .when(F.col("overall_status").isin(*FAILURE_STATUSES), F.lit(0))
        .otherwise(F.lit(None).cast(IntegerType())),
    )

    df = df.cache()
    before_count = df.count()
    df = df.filter(F.col("label").isNotNull())
    after_count = df.count()
    logger.info(
        "Filtered to trials with a resolved outcome: %d -> %d rows (%d excluded as ongoing/unknown status)",
        before_count,
        after_count,
        before_count - after_count,
    )

    return df.drop("start_date", "completion_date")


def run(limit: Optional[int] = None, output_path: str = DEFAULT_OUTPUT_PATH) -> None:
    """Runs the full processing pipeline end-to-end: Mongo -> clean -> features -> Parquet."""
    records = load_raw_records(limit=limit)
    if not records:
        logger.warning("No records to process. Exiting without writing output.")
        return

    spark = SparkSession.builder.appName("ClinicalPulse-ProcessingPipeline").master(SPARK_MASTER).getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    try:
        df = build_dataframe(spark, records)
        df = engineer_features(df)

        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        row_count = df.count()
        df.write.mode("overwrite").parquet(output_path)
        logger.info("Wrote processed dataset to '%s' (%d rows)", output_path, row_count)
    finally:
        spark.stop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Process raw ClinicalTrials.gov records into a model-ready Parquet dataset."
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Maximum number of raw documents to read from MongoDB."
    )
    parser.add_argument(
        "--output-path", type=str, default=DEFAULT_OUTPUT_PATH, help="Parquet output directory."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        run(limit=args.limit, output_path=args.output_path)
    except KeyboardInterrupt:
        logger.warning("Processing interrupted by user.")
        sys.exit(130)
    except Exception as exc:  # noqa: BLE001 - top-level safety net
        logger.exception("Fatal error during processing: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
