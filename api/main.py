"""
ClinicalPulse - FastAPI Backend

Serves processed trial data, on-demand and real-time predictions, model
performance metrics, and summary statistics to dashboard/app.py (and any
other client).

Usage:
    uvicorn api.main:app --reload
    python -m api.main    # runs uvicorn with host/port from .env
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from ml.predict import predict_trial_outcome

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("clinicalpulse.api")

POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5432")
POSTGRES_DB = os.getenv("POSTGRES_DB", "clinicalpulse")
POSTGRES_USER = os.getenv("POSTGRES_USER", "clinicalpulse")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "")
MODELS_DIR = os.getenv("MODELS_DIR", "models")

TRIAL_COLUMNS = (
    "nct_id, brief_title, overall_status, label, phase, sponsor_class, enrollment_count, "
    "enrollment_bucket, primary_condition, trial_duration_days, historical_sponsor_success_rate, "
    "condition_success_rate, num_locations, lead_sponsor_name"
)

app = FastAPI(
    title="ClinicalPulse API",
    description="Clinical trial outcome data, predictions, and model performance.",
    version="1.0.0",
)

_engine: Optional[Engine] = None


def get_engine() -> Engine:
    """Lazily creates the process-wide SQLAlchemy engine."""
    global _engine
    if _engine is None:
        _engine = create_engine(
            f"postgresql+psycopg2://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
        )
    return _engine


# --- Schemas ---


class Trial(BaseModel):
    nct_id: str
    brief_title: Optional[str] = None
    overall_status: Optional[str] = None
    label: int
    phase: int
    sponsor_class: int
    enrollment_count: int
    enrollment_bucket: str
    primary_condition: Optional[str] = None
    trial_duration_days: Optional[float] = None
    historical_sponsor_success_rate: float
    condition_success_rate: float
    num_locations: int
    lead_sponsor_name: Optional[str] = None


class PaginatedTrials(BaseModel):
    page: int
    page_size: int
    total: int
    items: List[Trial]


class RiskFactor(BaseModel):
    feature: str
    shap_value: float
    direction: str


class PredictionResponse(BaseModel):
    model: str
    success_probability: float
    predicted_label: int
    top_risk_factors: List[RiskFactor]


class RealtimePrediction(BaseModel):
    trial_id: str
    timestamp: str
    features: Dict[str, Any]
    prediction_probability: float
    predicted_outcome: int
    top_3_risk_factors: List[RiskFactor]


class ModelMetrics(BaseModel):
    name: str
    accuracy: float
    f1: float
    roc_auc: float
    confusion_matrix: List[List[int]]
    roc_curve: Dict[str, List[float]]
    feature_importance: Dict[str, float]


class ModelsPerformanceResponse(BaseModel):
    champion: str
    selected_at: str
    models: List[ModelMetrics]


class ConditionStat(BaseModel):
    condition: str
    trial_count: int
    success_rate: float


class SponsorStat(BaseModel):
    sponsor: str
    trial_count: int
    success_rate: float


class PhaseStat(BaseModel):
    phase: int
    trial_count: int
    success_rate: float


class StatsOverview(BaseModel):
    total_trials: int
    overall_success_rate: float
    success_rate_by_phase: List[PhaseStat]
    top_conditions: List[ConditionStat]
    top_sponsors: List[SponsorStat]


# --- Endpoints ---


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/trials", response_model=PaginatedTrials)
def get_trials(
    page: int = Query(1, ge=1, description="1-indexed page number"),
    page_size: int = Query(20, ge=1, le=100, description="Rows per page"),
) -> PaginatedTrials:
    """Returns a page of processed trials from PostgreSQL, ordered by NCT ID."""
    engine = get_engine()
    offset = (page - 1) * page_size
    with engine.connect() as conn:
        total = conn.execute(text("SELECT COUNT(*) FROM processed_trials")).scalar_one()
        rows = (
            conn.execute(
                text(f"SELECT {TRIAL_COLUMNS} FROM processed_trials ORDER BY nct_id LIMIT :limit OFFSET :offset"),
                {"limit": page_size, "offset": offset},
            )
            .mappings()
            .all()
        )
    return PaginatedTrials(page=page, page_size=page_size, total=total, items=[dict(r) for r in rows])


@app.get("/trials/{id}/predict", response_model=PredictionResponse)
def predict_trial(id: str) -> Dict[str, Any]:
    """Runs the champion model's prediction for the trial with this NCT ID."""
    engine = get_engine()
    with engine.connect() as conn:
        row = (
            conn.execute(
                text(
                    "SELECT phase, enrollment_count, trial_duration_days, sponsor_class, "
                    "historical_sponsor_success_rate, condition_success_rate, enrollment_bucket, num_locations "
                    "FROM processed_trials WHERE nct_id = :nct_id"
                ),
                {"nct_id": id},
            )
            .mappings()
            .first()
        )
    if row is None:
        raise HTTPException(status_code=404, detail=f"Trial '{id}' not found")
    return predict_trial_outcome(dict(row))


@app.get("/predictions/realtime", response_model=List[RealtimePrediction])
def get_realtime_predictions(
    limit: int = Query(50, ge=1, le=200, description="Max rows to return"),
) -> List[Dict[str, Any]]:
    """Returns the most recent predictions written by streaming/consumer.py."""
    engine = get_engine()
    with engine.connect() as conn:
        rows = (
            conn.execute(
                text(
                    "SELECT trial_id, timestamp, features, prediction_probability, predicted_outcome, "
                    "top_3_risk_factors FROM realtime_predictions ORDER BY id DESC LIMIT :limit"
                ),
                {"limit": limit},
            )
            .mappings()
            .all()
        )
    return [
        {
            "trial_id": r["trial_id"],
            "timestamp": r["timestamp"].isoformat(),
            "features": r["features"],
            "prediction_probability": r["prediction_probability"],
            "predicted_outcome": r["predicted_outcome"],
            "top_3_risk_factors": r["top_3_risk_factors"],
        }
        for r in rows
    ]


@app.get("/models/performance", response_model=ModelsPerformanceResponse)
def get_models_performance() -> Dict[str, Any]:
    """Returns the saved comparison metrics for all three trained models."""
    path = os.path.join(MODELS_DIR, "champion_model.json")
    if not os.path.exists(path):
        raise HTTPException(status_code=503, detail="No trained models found; run `python -m ml.train` first.")
    with open(path) as f:
        config = json.load(f)
    return {
        "champion": config["champion"],
        "selected_at": config["selected_at"],
        "models": list(config["models"].values()),
    }


@app.get("/stats/overview", response_model=StatsOverview)
def get_stats_overview() -> Dict[str, Any]:
    """Returns dataset-wide summary statistics for the dashboard's Overview page."""
    engine = get_engine()
    with engine.connect() as conn:
        total_trials = conn.execute(text("SELECT COUNT(*) FROM processed_trials")).scalar_one()
        overall_success_rate = conn.execute(text("SELECT AVG(label)::float FROM processed_trials")).scalar_one()

        success_rate_by_phase = (
            conn.execute(
                text(
                    "SELECT phase, COUNT(*) AS trial_count, AVG(label)::float AS success_rate "
                    "FROM processed_trials GROUP BY phase ORDER BY phase"
                )
            )
            .mappings()
            .all()
        )

        top_conditions = (
            conn.execute(
                text(
                    "SELECT primary_condition AS condition, COUNT(*) AS trial_count, AVG(label)::float AS success_rate "
                    "FROM processed_trials WHERE primary_condition IS NOT NULL "
                    "GROUP BY primary_condition ORDER BY trial_count DESC LIMIT 10"
                )
            )
            .mappings()
            .all()
        )

        # Sponsors need a minimum trial count, or a sponsor with one or two
        # trials and a lucky outcome would dominate a "top by success rate" list.
        top_sponsors = (
            conn.execute(
                text(
                    "SELECT lead_sponsor_name AS sponsor, COUNT(*) AS trial_count, AVG(label)::float AS success_rate "
                    "FROM processed_trials WHERE lead_sponsor_name IS NOT NULL "
                    "GROUP BY lead_sponsor_name HAVING COUNT(*) >= 3 ORDER BY success_rate DESC LIMIT 10"
                )
            )
            .mappings()
            .all()
        )

    return {
        "total_trials": total_trials,
        "overall_success_rate": overall_success_rate or 0.0,
        "success_rate_by_phase": [dict(r) for r in success_rate_by_phase],
        "top_conditions": [dict(r) for r in top_conditions],
        "top_sponsors": [dict(r) for r in top_sponsors],
    }


def main() -> None:
    import uvicorn

    uvicorn.run(
        "api.main:app",
        host=os.getenv("CLINICALPULSE_API_HOST", "0.0.0.0"),
        port=int(os.getenv("CLINICALPULSE_API_PORT", "8000")),
    )


if __name__ == "__main__":
    main()
