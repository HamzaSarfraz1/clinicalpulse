"""
ClinicalPulse - Model Inference

Loads whichever model ml/train.py selected as the champion and scores a
single trial, returning the predicted success probability plus the top 3
SHAP-based risk factors behind that prediction. Shared by the FastAPI
service (api/main.py) and the Kafka consumer (streaming/consumer.py), both
of which should import `predict_trial_outcome` rather than re-implement
model loading.

Usage:
    python -m ml.predict   # runs a demo prediction against a sample trial
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv

from ml.model_utils import (
    FEATURE_COLUMNS,
    REQUIRED_TRIAL_FIELDS,
    TorchProbabilityPredictor,
    TrialOutcomeNet,
    build_feature_frame,
    extract_positive_class_shap_values,
    top_features_for_row,
)

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("clinicalpulse.ml.predict")

MODELS_DIR = os.getenv("MODELS_DIR", "models")


class ChampionModel:
    """Loads the champion model (and its artifacts) once, for repeated predictions."""

    def __init__(self, models_dir: str = MODELS_DIR) -> None:
        with open(os.path.join(models_dir, "champion_model.json")) as f:
            self.config = json.load(f)
        self.name: str = self.config["champion"]

        self.imputer = joblib.load(os.path.join(models_dir, "imputer.joblib"))
        self.explainer = joblib.load(os.path.join(models_dir, f"shap_explainer_{self.name}.joblib"))

        self.scaler = None
        if self.name == "pytorch_nn":
            with open(os.path.join(models_dir, "pytorch_architecture.json")) as f:
                architecture = json.load(f)
            self.model = TrialOutcomeNet(input_dim=architecture["input_dim"])
            self.model.load_state_dict(
                torch.load(os.path.join(models_dir, "pytorch_model_state_dict.pt"), weights_only=True)
            )
            self.model.eval()
            self.scaler = joblib.load(os.path.join(models_dir, "pytorch_scaler.joblib"))
        else:
            self.model = joblib.load(os.path.join(models_dir, f"{self.name}_model.joblib"))

        logger.info("Loaded champion model '%s' from '%s'", self.name, models_dir)

    def _predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        if self.name == "pytorch_nn":
            return TorchProbabilityPredictor(self.model, self.scaler)(features.to_numpy())
        return self.model.predict_proba(features)[:, 1]

    def predict(self, trial: Dict[str, Any]) -> Dict[str, Any]:
        """
        Predicts the success probability for a single trial.

        `trial` must contain: phase, enrollment_count, trial_duration_days,
        sponsor_class, historical_sponsor_success_rate, condition_success_rate,
        enrollment_bucket, num_locations.
        """
        missing = [field for field in REQUIRED_TRIAL_FIELDS if field not in trial]
        if missing:
            raise ValueError(f"Missing required trial fields: {missing}")

        raw = pd.DataFrame([trial])
        features = build_feature_frame(raw)
        features = pd.DataFrame(self.imputer.transform(features), columns=FEATURE_COLUMNS)

        probability = float(self._predict_proba(features)[0])

        explanation = self.explainer(features)
        shap_row = extract_positive_class_shap_values(explanation.values)[0]
        top_risk_factors = top_features_for_row(shap_row, FEATURE_COLUMNS)

        return {
            "model": self.name,
            "success_probability": probability,
            "predicted_label": int(probability >= 0.5),
            "top_risk_factors": top_risk_factors,
        }


_champion_model: Optional[ChampionModel] = None


def get_champion_model() -> ChampionModel:
    """Returns the process-wide ChampionModel singleton, loading it on first use."""
    global _champion_model
    if _champion_model is None:
        _champion_model = ChampionModel()
    return _champion_model


def predict_trial_outcome(trial: Dict[str, Any]) -> Dict[str, Any]:
    """Convenience entry point for callers (FastAPI, Kafka consumer)."""
    return get_champion_model().predict(trial)


def main() -> None:
    sample_trial = {
        "phase": 3,
        "enrollment_count": 250,
        "trial_duration_days": 540,
        "sponsor_class": 4,
        "historical_sponsor_success_rate": 0.65,
        "condition_success_rate": 0.55,
        "enrollment_bucket": "medium",
        "num_locations": 12,
    }
    result = predict_trial_outcome(sample_trial)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
