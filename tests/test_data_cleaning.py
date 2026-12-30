"""
Unit tests for data cleaning / feature engineering:
- ml/model_utils.py's build_feature_frame (pandas, used at inference time)
- processing/spark_pipeline.py's clean_trials/engineer_features (PySpark,
  used by the batch ETL)

The Spark tests build small in-memory DataFrames directly (no MongoDB
connection), so they only exercise the cleaning/feature logic itself.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from ml.model_utils import FEATURE_COLUMNS, build_feature_frame


# --- ml/model_utils.build_feature_frame ---


def test_build_feature_frame_one_hot_encodes_enrollment_bucket():
    df = pd.DataFrame(
        [
            {
                "phase": 3,
                "enrollment_count": 250,
                "trial_duration_days": 540,
                "sponsor_class": 4,
                "historical_sponsor_success_rate": 0.65,
                "condition_success_rate": 0.55,
                "enrollment_bucket": "medium",
                "num_locations": 12,
            }
        ]
    )

    features = build_feature_frame(df)

    assert list(features.columns) == FEATURE_COLUMNS
    assert features.loc[0, "enrollment_bucket_medium"] == 1
    assert features.loc[0, "enrollment_bucket_small"] == 0
    assert features.loc[0, "enrollment_bucket_large"] == 0


def test_build_feature_frame_handles_quoted_name_column_type():
    # SQLAlchemy can hand back `quoted_name` (a str subclass) for text
    # columns, which previously broke sklearn's feature-name validation —
    # this guards against that regression (see ml/model_utils.py's comment).
    from sqlalchemy.sql.elements import quoted_name

    df = pd.DataFrame(
        [
            {
                "phase": 2,
                "enrollment_count": 80,
                "trial_duration_days": 300,
                "sponsor_class": 0,
                "historical_sponsor_success_rate": 0.5,
                "condition_success_rate": 0.5,
                "enrollment_bucket": quoted_name("small", False),
                "num_locations": 1,
            }
        ]
    )

    features = build_feature_frame(df)

    assert features.loc[0, "enrollment_bucket_small"] == 1
    assert all(isinstance(col, str) and type(col) is str for col in features.columns)


# --- processing/spark_pipeline (PySpark) ---


@pytest.fixture(scope="module")
def spark():
    pyspark = pytest.importorskip("pyspark")
    from pyspark.sql import SparkSession

    session = (
        SparkSession.builder.appName("clinicalpulse-tests")
        .master("local[1]")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


def _study(
    nct_id="NCT1",
    status="COMPLETED",
    phase="PHASE2",
    enrollment=100,
    sponsor_name="Sponsor A",
    sponsor_class="INDUSTRY",
    condition="Diabetes",
):
    return {
        "protocolSection": {
            "identificationModule": {"nctId": nct_id, "briefTitle": "Title"},
            "statusModule": {
                "overallStatus": status,
                "startDateStruct": {"date": "2020-01-01"},
                "completionDateStruct": {"date": "2021-01-01"},
            },
            "sponsorCollaboratorsModule": {"leadSponsor": {"name": sponsor_name, "class": sponsor_class}},
            "conditionsModule": {"conditions": [condition]},
            "designModule": {"studyType": "INTERVENTIONAL", "phases": [phase], "enrollmentInfo": {"count": enrollment}},
            "armsInterventionsModule": {"interventions": [{"name": "Drug A"}]},
            "contactsLocationsModule": {"locations": [{"facility": "Site 1", "city": "X", "state": "Y", "country": "US"}]},
        }
    }


def _load(spark, studies, tmp_path):
    # Written to a JSON file and read back (rather than
    # spark.createDataFrame(studies, ...)) because constructing a DataFrame
    # directly from Python dicts routes through a PySpark worker subprocess
    # that crashes under Python 3.12 in this environment; reading JSON goes
    # through the JVM's own parser instead, avoiding that path entirely.
    from processing.spark_pipeline import RAW_MONGO_SCHEMA

    path = tmp_path / "studies.json"
    path.write_text("\n".join(json.dumps(s) for s in studies))
    return spark.read.schema(RAW_MONGO_SCHEMA).json(str(path))


def test_clean_trials_assigns_labels_and_drops_unresolved(spark, tmp_path):
    from processing.spark_pipeline import clean_trials

    studies = [
        _study(nct_id="NCT1", status="COMPLETED"),
        _study(nct_id="NCT2", status="TERMINATED"),
        _study(nct_id="NCT3", status="RECRUITING"),  # unresolved outcome -> dropped
    ]
    df = clean_trials(_load(spark, studies, tmp_path))
    rows = {row["nct_id"]: row["label"] for row in df.collect()}

    assert rows == {"NCT1": 1, "NCT2": 0}
    assert "NCT3" not in rows


def test_clean_trials_drops_missing_critical_fields(spark, tmp_path):
    from processing.spark_pipeline import clean_trials

    studies = [_study(nct_id="NCT1", enrollment=None)]
    df = clean_trials(_load(spark, studies, tmp_path))

    assert df.count() == 0


def test_clean_trials_drops_non_numeric_phase(spark, tmp_path):
    from processing.spark_pipeline import clean_trials

    studies = [_study(nct_id="NCT1", phase="NA")]
    df = clean_trials(_load(spark, studies, tmp_path))

    assert df.count() == 0


def test_engineer_features_enrollment_bucket_thresholds(spark, tmp_path):
    from processing.spark_pipeline import clean_trials, engineer_features

    studies = [
        _study(nct_id="NCT1", enrollment=50),
        _study(nct_id="NCT2", enrollment=500),
        _study(nct_id="NCT3", enrollment=5000),
    ]
    df = engineer_features(clean_trials(_load(spark, studies, tmp_path)))
    buckets = {row["nct_id"]: row["enrollment_bucket"] for row in df.collect()}

    assert buckets == {"NCT1": "small", "NCT2": "medium", "NCT3": "large"}


def test_engineer_features_single_trial_sponsor_gets_neutral_prior(spark, tmp_path):
    from processing.spark_pipeline import clean_trials, engineer_features

    studies = [_study(nct_id="NCT1", sponsor_name="Only Sponsor", condition="Rare Disease")]
    df = engineer_features(clean_trials(_load(spark, studies, tmp_path)))
    row = df.collect()[0]

    assert row["historical_sponsor_success_rate"] == 0.5
    assert row["condition_success_rate"] == 0.5


def test_engineer_features_leave_one_out_success_rate(spark, tmp_path):
    from processing.spark_pipeline import clean_trials, engineer_features

    # Same sponsor, 2 trials: one success, one failure. Each trial's rate
    # should reflect the OTHER trial's outcome, not its own.
    studies = [
        _study(nct_id="NCT1", status="COMPLETED", sponsor_name="Shared Sponsor"),
        _study(nct_id="NCT2", status="TERMINATED", sponsor_name="Shared Sponsor"),
    ]
    df = engineer_features(clean_trials(_load(spark, studies, tmp_path)))
    rates = {row["nct_id"]: row["historical_sponsor_success_rate"] for row in df.collect()}

    assert rates["NCT1"] == 0.0  # the other trial (NCT2) failed
    assert rates["NCT2"] == 1.0  # the other trial (NCT1) succeeded
