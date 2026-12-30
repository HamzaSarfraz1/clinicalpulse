"""
ClinicalPulse - PySpark ETL Pipeline

Reads raw trial documents from the MongoDB "raw_trials" collection using the
native MongoDB Spark Connector, cleans and standardizes them, engineers
model-ready features, and writes the result both to Parquet (local today,
AWS S3 at deployment) and to a PostgreSQL "processed_trials" table for
model training (see ml/train.py).

Label definition:
    label = 1 (success): overallStatus == "COMPLETED"
    label = 0 (failure): overallStatus in {"TERMINATED", "WITHDRAWN", "SUSPENDED"}
    dropped:              any other status (e.g. "RECRUITING", "UNKNOWN") has
                          no resolved outcome yet.

Critical fields (phase, enrollmentCount, overallStatus, and nctId as the
trial's identifier) are required; trials missing any of them are dropped
before feature engineering.

Usage:
    python -m processing.spark_pipeline
    python -m processing.spark_pipeline --limit 5000
    python -m processing.spark_pipeline --output-path data/processed/trials_processed.parquet
    python -m processing.spark_pipeline --skip-postgres
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import Optional

from dotenv import load_dotenv
from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, IntegerType, StringType, StructField, StructType
from pyspark.sql.window import Window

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

# MongoDB Spark Connector (v10.x, format "mongodb") and the PostgreSQL JDBC
# driver, resolved from Maven Central via spark.jars.packages. Both are
# needed at SparkSession creation time, not just at read/write time.
SPARK_MONGO_CONNECTOR_PACKAGE = os.getenv(
    "SPARK_MONGO_CONNECTOR_PACKAGE", "org.mongodb.spark:mongo-spark-connector_2.12:10.3.0"
)
SPARK_POSTGRES_JDBC_PACKAGE = os.getenv("SPARK_POSTGRES_JDBC_PACKAGE", "org.postgresql:postgresql:42.7.3")

POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5432")
POSTGRES_DB = os.getenv("POSTGRES_DB", "clinicalpulse")
POSTGRES_USER = os.getenv("POSTGRES_USER", "clinicalpulse")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "")
POSTGRES_PROCESSED_TABLE = "processed_trials"

SUCCESS_STATUSES = {"COMPLETED"}
FAILURE_STATUSES = {"TERMINATED", "WITHDRAWN", "SUSPENDED"}

# ClinicalTrials.gov phase values map onto a simple 1-4 numeric scale.
# EARLY_PHASE1 is treated as phase 1; "NA" (non-interventional studies)
# has no numeric phase and is dropped as a missing critical field.
PHASE_NUMERIC_MAP = {
    "EARLY_PHASE1": 1,
    "PHASE1": 1,
    "PHASE2": 2,
    "PHASE3": 3,
    "PHASE4": 4,
}

# Ordinal encoding for ClinicalTrials.gov's sponsor class categories.
# Missing/unrecognized values fall back to "OTHER" rather than being
# dropped, since sponsorClass isn't one of the critical fields.
SPONSOR_CLASS_CODE_MAP = {
    "NIH": 0,
    "FED": 1,
    "OTHER_GOV": 2,
    "INDIV": 3,
    "INDUSTRY": 4,
    "NETWORK": 5,
    "OTHER": 6,
}

# Every field read from MongoDB is wrapped in a single-element array by the
# Phase 1 collector (ClinicalTrials.gov's `fields` projection always returns
# arrays). An explicit schema keeps this consistent regardless of what the
# connector's own sampling-based inference would otherwise guess.
RAW_MONGO_SCHEMA = StructType(
    [
        StructField("NCTId", ArrayType(StringType()), True),
        StructField("BriefTitle", ArrayType(StringType()), True),
        StructField("OverallStatus", ArrayType(StringType()), True),
        StructField("Phase", ArrayType(StringType()), True),
        StructField("Condition", ArrayType(StringType()), True),
        StructField("InterventionName", ArrayType(StringType()), True),
        StructField("EnrollmentCount", ArrayType(StringType()), True),
        StructField("StartDate", ArrayType(StringType()), True),
        StructField("CompletionDate", ArrayType(StringType()), True),
        StructField("LeadSponsorName", ArrayType(StringType()), True),
        StructField("LeadSponsorClass", ArrayType(StringType()), True),
        StructField("StudyType", ArrayType(StringType()), True),
        StructField("LocationFacility", ArrayType(StringType()), True),
        StructField("LocationCountry", ArrayType(StringType()), True),
    ]
)


def build_spark_session() -> SparkSession:
    """Creates a SparkSession configured with the Mongo + Postgres connector jars."""
    return (
        SparkSession.builder.appName("ClinicalPulse-ProcessingPipeline")
        .master(SPARK_MASTER)
        .config(
            "spark.jars.packages", f"{SPARK_MONGO_CONNECTOR_PACKAGE},{SPARK_POSTGRES_JDBC_PACKAGE}"
        )
        .config("spark.mongodb.read.connection.uri", MONGO_URI)
        .getOrCreate()
    )


def read_raw_trials(spark: SparkSession, limit: Optional[int] = None) -> DataFrame:
    """Reads the raw_trials collection from MongoDB via the Spark Mongo connector."""
    df = (
        spark.read.format("mongodb")
        .option("connection.uri", MONGO_URI)
        .option("database", MONGO_DB)
        .option("collection", MONGO_COLLECTION_RAW_TRIALS)
        .schema(RAW_MONGO_SCHEMA)
        .load()
    )
    if limit is not None:
        df = df.limit(limit)
    return df


def _first(column: str) -> Column:
    """Spark column expression for the first element of a list-valued field."""
    col = F.col(column)
    return F.when(F.size(col) > 0, F.element_at(col, 1))


def _map_lookup(column: Column, mapping: dict, default: Optional[int] = None) -> Column:
    """Builds a create_map lookup expression, falling back to `default` when unmatched."""
    pairs = [item for kv in mapping.items() for item in (F.lit(kv[0]), F.lit(kv[1]))]
    lookup = F.create_map(*pairs)[column]
    return F.coalesce(lookup, F.lit(default)) if default is not None else lookup


def clean_trials(df: DataFrame) -> DataFrame:
    """Flattens, standardizes, and filters raw trial records (see module docstring)."""
    df = df.select(
        _first("NCTId").alias("nct_id"),
        _first("BriefTitle").alias("brief_title"),
        F.upper(F.trim(_first("OverallStatus"))).alias("overall_status"),
        F.upper(F.trim(_first("Phase"))).alias("phase_raw"),
        F.coalesce(_first("EnrollmentCount").cast(IntegerType()), F.lit(None).cast(IntegerType())).alias(
            "enrollment_count"
        ),
        _first("StartDate").alias("start_date_raw"),
        _first("CompletionDate").alias("completion_date_raw"),
        _first("LeadSponsorName").alias("lead_sponsor_name"),
        F.coalesce(F.upper(F.trim(_first("LeadSponsorClass"))), F.lit("OTHER")).alias("sponsor_class_raw"),
        F.coalesce(_first("StudyType"), F.lit("UNKNOWN")).alias("study_type"),
        _first("Condition").alias("primary_condition"),
        F.size(F.coalesce(F.col("Condition"), F.array())).alias("num_conditions"),
        F.size(F.coalesce(F.col("InterventionName"), F.array())).alias("num_interventions"),
        F.size(F.coalesce(F.col("LocationFacility"), F.array())).alias("num_locations"),
        F.size(F.array_distinct(F.coalesce(F.col("LocationCountry"), F.array()))).alias("num_countries"),
    )

    # --- Remove trials with missing critical fields ---
    before_critical = df.count()
    df = df.filter(
        F.col("nct_id").isNotNull()
        & F.col("phase_raw").isNotNull()
        & F.col("enrollment_count").isNotNull()
        & F.col("overall_status").isNotNull()
    )
    after_critical = df.count()
    logger.info(
        "Critical-field check: %d -> %d trials (%d dropped for missing nctId/phase/enrollmentCount/overallStatus)",
        before_critical,
        after_critical,
        before_critical - after_critical,
    )

    # --- Standardize overallStatus into a binary label ---
    df = df.withColumn(
        "label",
        F.when(F.col("overall_status").isin(*SUCCESS_STATUSES), F.lit(1))
        .when(F.col("overall_status").isin(*FAILURE_STATUSES), F.lit(0))
        .otherwise(F.lit(None).cast(IntegerType())),
    )
    before_label = df.count()
    df = df.filter(F.col("label").isNotNull())
    after_label = df.count()
    logger.info(
        "Outcome-resolution check: %d -> %d trials (%d dropped as ongoing/unresolved status)",
        before_label,
        after_label,
        before_label - after_label,
    )

    # --- Normalize date fields; compute trial duration ---
    df = df.withColumn(
        "start_date",
        F.coalesce(F.to_date("start_date_raw", "yyyy-MM-dd"), F.to_date("start_date_raw", "yyyy-MM")),
    ).withColumn(
        "completion_date",
        F.coalesce(F.to_date("completion_date_raw", "yyyy-MM-dd"), F.to_date("completion_date_raw", "yyyy-MM")),
    )
    df = df.withColumn("trial_duration_days", F.datediff("completion_date", "start_date"))

    # --- Standardize phase to numeric (1-4); drop trials with no numeric phase ---
    df = df.withColumn("phase", _map_lookup(F.col("phase_raw"), PHASE_NUMERIC_MAP))
    before_phase = df.count()
    df = df.filter(F.col("phase").isNotNull())
    after_phase = df.count()
    logger.info(
        "Phase standardization: %d -> %d trials (%d dropped for non-numeric phase, e.g. 'NA')",
        before_phase,
        after_phase,
        before_phase - after_phase,
    )

    # --- Encode sponsorClass as numeric (not a critical field: unmatched -> OTHER) ---
    df = df.withColumn(
        "sponsor_class",
        _map_lookup(F.col("sponsor_class_raw"), SPONSOR_CLASS_CODE_MAP, default=SPONSOR_CLASS_CODE_MAP["OTHER"]),
    )

    return df.drop("phase_raw", "sponsor_class_raw", "start_date_raw", "completion_date_raw")


def engineer_features(df: DataFrame) -> DataFrame:
    """Adds historical sponsor/condition success rates and an enrollment-size bucket."""
    # Leave-one-out success rate per sponsor/condition: excluding the trial's
    # own label avoids the feature trivially encoding the label it predicts.
    # Sponsors/conditions with only one trial in the dataset get a neutral
    # 0.5 prior since there's no other history to learn from.
    sponsor_window = Window.partitionBy("lead_sponsor_name")
    df = (
        df.withColumn("_sponsor_trial_count", F.count("label").over(sponsor_window))
        .withColumn("_sponsor_success_count", F.sum("label").over(sponsor_window))
        .withColumn(
            "historical_sponsor_success_rate",
            F.when(
                F.col("_sponsor_trial_count") > 1,
                (F.col("_sponsor_success_count") - F.col("label")) / (F.col("_sponsor_trial_count") - 1),
            ).otherwise(F.lit(0.5)),
        )
        .drop("_sponsor_trial_count", "_sponsor_success_count")
    )

    condition_window = Window.partitionBy("primary_condition")
    df = (
        df.withColumn("_condition_trial_count", F.count("label").over(condition_window))
        .withColumn("_condition_success_count", F.sum("label").over(condition_window))
        .withColumn(
            "condition_success_rate",
            F.when(
                F.col("_condition_trial_count") > 1,
                (F.col("_condition_success_count") - F.col("label")) / (F.col("_condition_trial_count") - 1),
            ).otherwise(F.lit(0.5)),
        )
        .drop("_condition_trial_count", "_condition_success_count")
    )

    df = df.withColumn(
        "enrollment_bucket",
        F.when(F.col("enrollment_count") < 100, F.lit("small"))
        .when(F.col("enrollment_count") <= 1000, F.lit("medium"))
        .otherwise(F.lit("large")),
    )

    return df


def write_parquet(df: DataFrame, output_path: str) -> None:
    """Writes the processed DataFrame to Parquet, overwriting any prior output."""
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    df.write.mode("overwrite").parquet(output_path)


def write_postgres(df: DataFrame) -> None:
    """Writes the processed DataFrame to the PostgreSQL 'processed_trials' table."""
    jdbc_url = f"jdbc:postgresql://{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
    (
        df.write.format("jdbc")
        .option("url", jdbc_url)
        .option("dbtable", POSTGRES_PROCESSED_TABLE)
        .option("user", POSTGRES_USER)
        .option("password", POSTGRES_PASSWORD)
        .option("driver", "org.postgresql.Driver")
        .mode("overwrite")
        .save()
    )


def run(limit: Optional[int] = None, output_path: str = DEFAULT_OUTPUT_PATH, skip_postgres: bool = False) -> None:
    """Runs the full ETL pipeline end-to-end: MongoDB -> clean -> features -> Parquet + PostgreSQL."""
    spark = build_spark_session()
    spark.sparkContext.setLogLevel("WARN")

    try:
        raw_df = read_raw_trials(spark, limit=limit)
        raw_count = raw_df.count()
        logger.info("Step 1/5 - Read: %d raw documents from MongoDB collection '%s'", raw_count, MONGO_COLLECTION_RAW_TRIALS)

        if raw_count == 0:
            logger.warning("No raw documents found. Exiting without writing output.")
            return

        cleaned_df = clean_trials(raw_df).cache()
        cleaned_count = cleaned_df.count()
        logger.info("Step 2/5 - Clean: %d trials remain after cleaning and standardization", cleaned_count)

        if cleaned_count == 0:
            logger.warning("No trials remain after cleaning. Exiting without writing output.")
            return

        featured_df = engineer_features(cleaned_df).cache()
        featured_count = featured_df.count()
        logger.info("Step 3/5 - Feature engineering: %d trials with engineered features", featured_count)

        write_parquet(featured_df, output_path)
        logger.info("Step 4/5 - Saved %d processed trials to Parquet at '%s'", featured_count, output_path)

        if skip_postgres:
            logger.info("Step 5/5 - Skipped PostgreSQL write (--skip-postgres)")
        else:
            write_postgres(featured_df)
            logger.info(
                "Step 5/5 - Saved %d processed trials to PostgreSQL table '%s'",
                featured_count,
                POSTGRES_PROCESSED_TABLE,
            )

        cleaned_df.unpersist()
        featured_df.unpersist()
    finally:
        spark.stop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PySpark ETL pipeline: raw MongoDB trials -> processed Parquet + PostgreSQL.")
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of raw documents to read from MongoDB.")
    parser.add_argument("--output-path", type=str, default=DEFAULT_OUTPUT_PATH, help="Parquet output directory.")
    parser.add_argument(
        "--skip-postgres", action="store_true", help="Skip writing to the PostgreSQL 'processed_trials' table."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        run(limit=args.limit, output_path=args.output_path, skip_postgres=args.skip_postgres)
    except KeyboardInterrupt:
        logger.warning("Processing interrupted by user.")
        sys.exit(130)
    except Exception as exc:  # noqa: BLE001 - top-level safety net
        logger.exception("Fatal error during processing: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
