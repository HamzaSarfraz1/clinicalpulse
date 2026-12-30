"""
Unit tests for ml/predict.py's prediction function.

ChampionModel normally loads real joblib/SHAP artifacts from disk (see
ml/train.py). These tests build a ChampionModel around fake imputer/model/
explainer stand-ins instead, so the prediction logic (feature building,
probability computation, SHAP formatting, required-field validation) is
tested without needing a trained model on disk.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import ml.predict as predict_module
from ml.model_utils import FEATURE_COLUMNS
from ml.predict import ChampionModel, predict_trial_outcome

SAMPLE_TRIAL = {
    "phase": 3,
    "enrollment_count": 250,
    "trial_duration_days": 540,
    "sponsor_class": 4,
    "historical_sponsor_success_rate": 0.65,
    "condition_success_rate": 0.55,
    "enrollment_bucket": "medium",
    "num_locations": 12,
}


class FakeImputer:
    def transform(self, X):
        return X.to_numpy()


class FakeTreeModel:
    """Stands in for XGBoost/CatBoost: predict_proba returns a fixed probability."""

    def __init__(self, positive_probability: float) -> None:
        self.positive_probability = positive_probability

    def predict_proba(self, X):
        n = len(X)
        return np.column_stack([1 - np.full(n, self.positive_probability), np.full(n, self.positive_probability)])


class FakeExplainer:
    """Returns a fixed SHAP value per feature, highest magnitude on enrollment_count."""

    def __call__(self, X):
        n = len(X)
        row = np.zeros(len(FEATURE_COLUMNS))
        row[FEATURE_COLUMNS.index("enrollment_count")] = 0.9
        row[FEATURE_COLUMNS.index("phase")] = -0.2
        return SimpleNamespace(values=np.tile(row, (n, 1)))


def make_fake_champion_model(positive_probability: float = 0.7) -> ChampionModel:
    model = ChampionModel.__new__(ChampionModel)
    model.name = "fake_tree_model"
    model.imputer = FakeImputer()
    model.model = FakeTreeModel(positive_probability)
    model.scaler = None
    model.explainer = FakeExplainer()
    return model


def test_predict_returns_expected_shape():
    model = make_fake_champion_model(positive_probability=0.7)

    result = model.predict(SAMPLE_TRIAL)

    assert result["model"] == "fake_tree_model"
    assert result["predicted_label"] == 1
    assert result["success_probability"] == pytest.approx(0.7)
    assert len(result["top_risk_factors"]) == 3
    assert result["top_risk_factors"][0]["feature"] == "enrollment_count"
    assert result["top_risk_factors"][0]["direction"] == "increases_success"


def test_predict_label_is_zero_below_threshold():
    model = make_fake_champion_model(positive_probability=0.2)

    result = model.predict(SAMPLE_TRIAL)

    assert result["predicted_label"] == 0
    assert result["success_probability"] == pytest.approx(0.2)


def test_predict_raises_on_missing_required_field():
    model = make_fake_champion_model()
    incomplete_trial = dict(SAMPLE_TRIAL)
    del incomplete_trial["enrollment_count"]

    with pytest.raises(ValueError, match="enrollment_count"):
        model.predict(incomplete_trial)


def test_predict_trial_outcome_uses_champion_model_singleton(monkeypatch):
    fake_model = make_fake_champion_model(positive_probability=0.9)
    monkeypatch.setattr(predict_module, "get_champion_model", lambda: fake_model)

    result = predict_trial_outcome(SAMPLE_TRIAL)

    assert result["success_probability"] == pytest.approx(0.9)
