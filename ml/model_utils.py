"""
ClinicalPulse - Shared ML Utilities

Feature engineering shared between ml/train.py and ml/predict.py, the
PyTorch model architecture, and a picklable prediction-function wrapper
around it. Keeping these in their own module (rather than defined inline
in train.py) is what lets joblib-saved artifacts built around them
(the PyTorch SHAP explainer) be loaded back in predict.py: unpickling
requires the class to be importable from the exact module path it was
pickled from.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from torch import nn

# Feature set requested for Phase 3, as columns in the processed_trials table.
NUMERIC_FEATURES: List[str] = [
    "phase",
    "enrollment_count",
    "trial_duration_days",
    "sponsor_class",
    "historical_sponsor_success_rate",
    "condition_success_rate",
    "num_locations",
]

# Fixed category order (must match the enrollment_bucket values produced by
# processing/spark_pipeline.py) so one-hot encoding a single-row prediction
# always yields the same columns as training, even when that one row can
# only ever be one bucket.
ENROLLMENT_BUCKET_CATEGORIES: List[str] = ["small", "medium", "large"]

FEATURE_COLUMNS: List[str] = NUMERIC_FEATURES + [
    f"enrollment_bucket_{category}" for category in ENROLLMENT_BUCKET_CATEGORIES
]

REQUIRED_TRIAL_FIELDS: List[str] = NUMERIC_FEATURES + ["enrollment_bucket"]


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """
    Selects and encodes the model's input features from a DataFrame shaped
    like the processed_trials table (or a single-row DataFrame built from a
    prediction request dict). Always returns columns in FEATURE_COLUMNS
    order, regardless of how many enrollment_bucket categories appear.
    """
    # SQLAlchemy/pandas can yield column values typed as `quoted_name` (a str
    # subclass) rather than plain str, which sklearn's feature-name
    # validation rejects outright — force plain str before encoding.
    bucket = pd.Categorical(df["enrollment_bucket"].astype(str), categories=ENROLLMENT_BUCKET_CATEGORIES)
    dummies = pd.get_dummies(bucket, prefix="enrollment_bucket").astype(int)
    dummies.columns = [str(col) for col in dummies.columns]
    features = pd.concat(
        [df[NUMERIC_FEATURES].reset_index(drop=True), dummies.reset_index(drop=True)], axis=1
    )
    features.columns = [str(col) for col in features.columns]
    return features[FEATURE_COLUMNS]


def extract_positive_class_shap_values(values: np.ndarray) -> np.ndarray:
    """
    Normalizes a SHAP Explanation's `.values` to shape (n_samples,
    n_features) for the positive (success) class. Different SHAP/model
    combinations return either a single 2D array already, or a 3D array
    with a trailing per-class axis — this makes downstream code agnostic
    to which one a given explainer produced.
    """
    values = np.asarray(values)
    if values.ndim == 3:
        return values[:, :, 1]
    return values


def top_features_for_row(shap_row: np.ndarray, feature_columns: List[str], top_n: int = 3) -> List[Dict[str, Any]]:
    """Returns the top-N features by absolute SHAP contribution for one prediction."""
    order = np.argsort(np.abs(shap_row))[::-1][:top_n]
    return [
        {
            "feature": feature_columns[i],
            "shap_value": float(shap_row[i]),
            "direction": "increases_success" if shap_row[i] > 0 else "decreases_success",
        }
        for i in order
    ]


class TrialOutcomeNet(nn.Module):
    """Feedforward network: input -> 128 (ReLU) -> 64 (ReLU) -> dropout(0.3) -> 32 (ReLU) -> 1 (sigmoid)."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class TorchProbabilityPredictor:
    """
    Picklable array-in/array-out callable wrapping TrialOutcomeNet, so SHAP
    (and anything else expecting a scikit-learn-style prediction function)
    can treat the PyTorch model the same way as the tree models. Must stay
    a module-level class (not a closure) so joblib can pickle a SHAP
    explainer built around it.
    """

    def __init__(self, model: TrialOutcomeNet, scaler: Any) -> None:
        self.model = model
        self.scaler = scaler

    def __call__(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(np.asarray(X))
        self.model.eval()
        with torch.no_grad():
            probabilities = self.model(torch.tensor(X_scaled, dtype=torch.float32)).numpy().flatten()
        return probabilities
