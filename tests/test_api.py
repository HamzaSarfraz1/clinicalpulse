"""
Unit tests for api/main.py's FastAPI endpoints.

All PostgreSQL access goes through a mocked engine (api_main.get_engine is
monkeypatched per-test), so these run without a real database. The ML
prediction call in /trials/{id}/predict is likewise monkeypatched so these
tests don't need a trained champion model on disk.
"""

from __future__ import annotations

from unittest.mock import MagicMock

from fastapi.testclient import TestClient

import api.main as api_main

client = TestClient(api_main.app)


def _query_result(scalar=None, rows=None, row=None):
    """Builds a fake SQLAlchemy CursorResult supporting whichever of
    .scalar_one() / .mappings().all() / .mappings().first() the caller uses."""
    result = MagicMock()
    result.scalar_one.return_value = scalar
    result.mappings.return_value.all.return_value = rows or []
    result.mappings.return_value.first.return_value = row
    return result


def _mock_engine(execute_results):
    """Builds a mock engine whose `with engine.connect() as conn` yields a
    connection whose conn.execute(...) returns `execute_results` in order."""
    conn = MagicMock()
    conn.execute.side_effect = execute_results
    engine = MagicMock()
    engine.connect.return_value.__enter__.return_value = conn
    return engine


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_get_trials(monkeypatch):
    trial_row = {
        "nct_id": "NCT00000001",
        "brief_title": "A Trial",
        "overall_status": "COMPLETED",
        "label": 1,
        "phase": 3,
        "sponsor_class": 4,
        "enrollment_count": 250,
        "enrollment_bucket": "medium",
        "primary_condition": "Diabetes",
        "trial_duration_days": 540.0,
        "historical_sponsor_success_rate": 0.7,
        "condition_success_rate": 0.6,
        "num_locations": 5,
        "lead_sponsor_name": "Example Sponsor",
    }
    engine = _mock_engine([_query_result(scalar=1), _query_result(rows=[trial_row])])
    monkeypatch.setattr(api_main, "get_engine", lambda: engine)

    response = client.get("/trials", params={"page": 1, "page_size": 20})

    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 1
    assert body["items"][0]["nct_id"] == "NCT00000001"


def test_predict_trial_found(monkeypatch):
    row = {
        "phase": 3,
        "enrollment_count": 250,
        "trial_duration_days": 540,
        "sponsor_class": 4,
        "historical_sponsor_success_rate": 0.7,
        "condition_success_rate": 0.6,
        "enrollment_bucket": "medium",
        "num_locations": 5,
    }
    engine = _mock_engine([_query_result(row=row)])
    monkeypatch.setattr(api_main, "get_engine", lambda: engine)

    fake_result = {
        "model": "catboost",
        "success_probability": 0.81,
        "predicted_label": 1,
        "top_risk_factors": [{"feature": "enrollment_count", "shap_value": 0.5, "direction": "increases_success"}],
    }
    monkeypatch.setattr(api_main, "predict_trial_outcome", lambda trial: fake_result)

    response = client.get("/trials/NCT00000001/predict")

    assert response.status_code == 200
    assert response.json() == fake_result


def test_predict_trial_not_found(monkeypatch):
    engine = _mock_engine([_query_result(row=None)])
    monkeypatch.setattr(api_main, "get_engine", lambda: engine)

    response = client.get("/trials/NCT_MISSING/predict")

    assert response.status_code == 404


def test_get_realtime_predictions(monkeypatch):
    realtime_row = {
        "trial_id": "SIM-ABC123",
        "timestamp": MagicMock(isoformat=lambda: "2026-01-01T00:00:00+00:00"),
        "features": {"phase": 2},
        "prediction_probability": 0.42,
        "predicted_outcome": 0,
        "top_3_risk_factors": [{"feature": "phase", "shap_value": -0.1, "direction": "decreases_success"}],
    }
    engine = _mock_engine([_query_result(rows=[realtime_row])])
    monkeypatch.setattr(api_main, "get_engine", lambda: engine)

    response = client.get("/predictions/realtime", params={"limit": 50})

    assert response.status_code == 200
    body = response.json()
    assert len(body) == 1
    assert body[0]["trial_id"] == "SIM-ABC123"
    assert body[0]["timestamp"] == "2026-01-01T00:00:00+00:00"


def test_get_models_performance_found(monkeypatch, tmp_path):
    champion_config = {
        "champion": "catboost",
        "selected_at": "2026-01-01T00:00:00+00:00",
        "models": {
            "catboost": {
                "name": "catboost",
                "accuracy": 0.86,
                "f1": 0.92,
                "roc_auc": 0.84,
                "confusion_matrix": [[10, 2], [3, 20]],
                "roc_curve": {"fpr": [0.0, 1.0], "tpr": [0.0, 1.0]},
                "feature_importance": {"enrollment_count": 0.5},
            }
        },
    }
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "champion_model.json").write_text(__import__("json").dumps(champion_config))
    monkeypatch.setattr(api_main, "MODELS_DIR", str(models_dir))

    response = client.get("/models/performance")

    assert response.status_code == 200
    body = response.json()
    assert body["champion"] == "catboost"
    assert body["models"][0]["name"] == "catboost"


def test_get_models_performance_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(api_main, "MODELS_DIR", str(tmp_path / "does-not-exist"))

    response = client.get("/models/performance")

    assert response.status_code == 503


def test_get_stats_overview(monkeypatch):
    engine = _mock_engine(
        [
            _query_result(scalar=1269),
            _query_result(scalar=0.81),
            _query_result(rows=[{"phase": 3, "trial_count": 400, "success_rate": 0.85}]),
            _query_result(rows=[{"condition": "Diabetes", "trial_count": 20, "success_rate": 0.9}]),
            _query_result(rows=[{"sponsor": "Example Sponsor", "trial_count": 5, "success_rate": 1.0}]),
        ]
    )
    monkeypatch.setattr(api_main, "get_engine", lambda: engine)

    response = client.get("/stats/overview")

    assert response.status_code == 200
    body = response.json()
    assert body["total_trials"] == 1269
    assert body["success_rate_by_phase"][0]["phase"] == 3
