"""
ClinicalPulse - Model Training

Trains three clinical trial outcome classifiers (XGBoost, CatBoost, and a
PyTorch feedforward network) on the "processed_trials" PostgreSQL table
written by processing/spark_pipeline.py, evaluates and compares them,
computes SHAP explanations for all three, and records whichever model
performs best as the "champion" for ml/predict.py to serve.

Features used: phase, enrollment_count, trial_duration_days, sponsor_class,
historical_sponsor_success_rate, condition_success_rate, enrollment_bucket
(one-hot encoded), num_locations.
Target: label (1 = success/COMPLETED, 0 = failure).

Usage:
    python -m ml.train
"""

from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
import torch.optim as optim
from catboost import CatBoostClassifier
from dotenv import load_dotenv
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.metrics import roc_curve as sk_roc_curve
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sqlalchemy import create_engine
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from ml.model_utils import (
    FEATURE_COLUMNS,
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
logger = logging.getLogger("clinicalpulse.ml.train")

# --- Configuration ---
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5432")
POSTGRES_DB = os.getenv("POSTGRES_DB", "clinicalpulse")
POSTGRES_USER = os.getenv("POSTGRES_USER", "clinicalpulse")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "")
PROCESSED_TABLE = "processed_trials"

MODELS_DIR = os.getenv("MODELS_DIR", "models")
RANDOM_STATE = 42
TEST_SIZE = 0.2

# SHAP's kernel-based explainer (used for the PyTorch model, which isn't
# tree-based) is far slower than TreeExplainer, so background/sample sizes
# are capped rather than run against the full dataset.
SHAP_BACKGROUND_SIZE = 100
SHAP_SAMPLE_SIZE = 200

NN_EPOCHS = 50
NN_BATCH_SIZE = 32
NN_LEARNING_RATE = 1e-3


@dataclass
class ModelResult:
    name: str
    accuracy: float
    f1: float
    roc_auc: float
    confusion_matrix: List[List[int]]
    roc_curve: Dict[str, List[float]]
    # Populated after SHAP values are computed (mean absolute SHAP value per
    # feature) — kept here, rather than as a separate artifact, so the API's
    # /models/performance endpoint has one place to read all of a model's
    # comparison data from.
    feature_importance: Dict[str, float] = field(default_factory=dict)


def load_data() -> pd.DataFrame:
    """Loads the processed_trials table from PostgreSQL."""
    engine = create_engine(
        f"postgresql+psycopg2://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
    )
    df = pd.read_sql_table(PROCESSED_TABLE, engine)
    logger.info("Loaded %d rows from PostgreSQL table '%s'", len(df), PROCESSED_TABLE)
    return df


def prepare_data(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, SimpleImputer]:
    """Builds the feature matrix, splits it 80/20 stratified, and imputes missing values."""
    X = build_feature_frame(df)
    y = df["label"].astype(int).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    logger.info(
        "Split %d rows into %d train / %d test (stratified on label)", len(X), len(X_train), len(X_test)
    )

    # trial_duration_days can be null (e.g. missing start/completion date);
    # every other feature is guaranteed non-null by processing/spark_pipeline.py.
    imputer = SimpleImputer(strategy="median")
    X_train_imputed = pd.DataFrame(imputer.fit_transform(X_train), columns=FEATURE_COLUMNS)
    X_test_imputed = pd.DataFrame(imputer.transform(X_test), columns=FEATURE_COLUMNS)

    return X_train_imputed, X_test_imputed, y_train, y_test, imputer


def evaluate_model(name: str, y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> ModelResult:
    """Computes accuracy, F1, AUC-ROC, the confusion matrix, and the ROC curve for one model."""
    fpr, tpr, _ = sk_roc_curve(y_true, y_proba)
    result = ModelResult(
        name=name,
        accuracy=accuracy_score(y_true, y_pred),
        f1=f1_score(y_true, y_pred),
        roc_auc=roc_auc_score(y_true, y_proba),
        confusion_matrix=confusion_matrix(y_true, y_pred).tolist(),
        roc_curve={"fpr": fpr.tolist(), "tpr": tpr.tolist()},
    )
    logger.info(
        "[%s] accuracy=%.4f f1=%.4f roc_auc=%.4f confusion_matrix=%s",
        name,
        result.accuracy,
        result.f1,
        result.roc_auc,
        result.confusion_matrix,
    )
    return result


def train_xgboost(
    X_train: pd.DataFrame, y_train: np.ndarray, X_test: pd.DataFrame, y_test: np.ndarray
) -> Tuple[XGBClassifier, ModelResult]:
    """Trains an XGBoost classifier, tuned via GridSearchCV."""
    logger.info("Training XGBoost (GridSearchCV hyperparameter tuning)...")
    param_grid = {
        "max_depth": [3, 5, 7],
        "n_estimators": [100, 200],
        "learning_rate": [0.01, 0.1],
    }
    base_model = XGBClassifier(objective="binary:logistic", eval_metric="logloss", random_state=RANDOM_STATE)
    search = GridSearchCV(base_model, param_grid, scoring="roc_auc", cv=5, n_jobs=-1)
    search.fit(X_train, y_train)
    model = search.best_estimator_
    logger.info("Best XGBoost params: %s", search.best_params_)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    result = evaluate_model("xgboost", y_test, y_pred, y_proba)

    joblib.dump(model, os.path.join(MODELS_DIR, "xgboost_model.joblib"))
    return model, result


def train_catboost(
    X_train: pd.DataFrame, y_train: np.ndarray, X_test: pd.DataFrame, y_test: np.ndarray
) -> Tuple[CatBoostClassifier, ModelResult]:
    """Trains a CatBoost classifier."""
    logger.info("Training CatBoost...")
    model = CatBoostClassifier(iterations=300, depth=6, learning_rate=0.05, random_seed=RANDOM_STATE, verbose=False)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test).ravel()
    y_proba = model.predict_proba(X_test)[:, 1]
    result = evaluate_model("catboost", y_test, y_pred, y_proba)

    joblib.dump(model, os.path.join(MODELS_DIR, "catboost_model.joblib"))
    return model, result


def train_pytorch_nn(
    X_train: pd.DataFrame, y_train: np.ndarray, X_test: pd.DataFrame, y_test: np.ndarray
) -> Tuple[TrialOutcomeNet, StandardScaler, ModelResult]:
    """Trains the PyTorch feedforward network (see ml.model_utils.TrialOutcomeNet)."""
    logger.info("Training PyTorch feedforward network...")
    # Fit on plain ndarrays (not the DataFrame) so the scaler never tracks
    # feature names — TorchProbabilityPredictor feeds it unnamed SHAP sample
    # arrays, which would otherwise trigger a name-mismatch warning on every call.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train.to_numpy())
    X_test_scaled = scaler.transform(X_test.to_numpy())

    train_dataset = TensorDataset(
        torch.tensor(X_train_scaled, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32).unsqueeze(1),
    )
    train_loader = DataLoader(train_dataset, batch_size=NN_BATCH_SIZE, shuffle=True)

    model = TrialOutcomeNet(input_dim=X_train_scaled.shape[1])
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=NN_LEARNING_RATE)

    model.train()
    for epoch in range(1, NN_EPOCHS + 1):
        epoch_loss = 0.0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * batch_X.size(0)
        epoch_loss /= len(train_dataset)
        if epoch == 1 or epoch % 10 == 0:
            logger.info("PyTorch NN epoch %d/%d — loss=%.4f", epoch, NN_EPOCHS, epoch_loss)

    model.eval()
    with torch.no_grad():
        y_proba = model(torch.tensor(X_test_scaled, dtype=torch.float32)).numpy().flatten()
    y_pred = (y_proba >= 0.5).astype(int)

    result = evaluate_model("pytorch_nn", y_test, y_pred, y_proba)

    torch.save(model.state_dict(), os.path.join(MODELS_DIR, "pytorch_model_state_dict.pt"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "pytorch_scaler.joblib"))
    with open(os.path.join(MODELS_DIR, "pytorch_architecture.json"), "w") as f:
        json.dump({"input_dim": X_train_scaled.shape[1]}, f, indent=2)

    return model, scaler, result


def compute_and_save_shap(
    name: str,
    model_kind: str,
    model,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    scaler: StandardScaler | None = None,
) -> Dict[str, float]:
    """
    Computes SHAP values for a sample of the test set, logs the top-3
    features behind a few example predictions, and saves the explainer
    object for reuse at inference time (ml/predict.py).

    model_kind: "tree" (XGBoost/CatBoost) or "nn" (the PyTorch model).

    Returns each feature's mean absolute SHAP value over the sample, used
    as a model-agnostic feature importance score (comparable across all
    three model types, unlike XGBoost/CatBoost's native gain-based
    importances, which the PyTorch model has no equivalent for).
    """
    sample = X_test.iloc[:SHAP_SAMPLE_SIZE].reset_index(drop=True)

    if model_kind == "tree":
        explainer = shap.TreeExplainer(model)
    else:
        background = shap.sample(X_train, SHAP_BACKGROUND_SIZE, random_state=RANDOM_STATE)
        predictor = TorchProbabilityPredictor(model, scaler)
        explainer = shap.Explainer(predictor, background)

    explanation = explainer(sample)
    shap_values = extract_positive_class_shap_values(explanation.values)

    joblib.dump(explainer, os.path.join(MODELS_DIR, f"shap_explainer_{name}.joblib"))
    logger.info("Saved SHAP explainer for '%s' (sample size=%d)", name, len(sample))

    for i in range(min(3, len(sample))):
        logger.info(
            "[%s] example #%d top-3 risk factors: %s",
            name,
            i,
            top_features_for_row(shap_values[i], FEATURE_COLUMNS),
        )

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    return {feature: float(value) for feature, value in zip(FEATURE_COLUMNS, mean_abs_shap)}


def print_comparison_table(results: List[ModelResult]) -> None:
    """Prints a side-by-side comparison of all trained models' metrics."""
    table = pd.DataFrame(
        [{"Model": r.name, "Accuracy": r.accuracy, "F1": r.f1, "AUC-ROC": r.roc_auc} for r in results]
    ).set_index("Model").round(4).to_string()

    banner = "=" * 60
    print(f"\n{banner}\nClinicalPulse — Model Comparison\n{banner}")
    print(table)
    print(f"{banner}\n")
    logger.info("Final model comparison:\n%s", table)


def select_champion(results: List[ModelResult]) -> ModelResult:
    """Selects the best model by AUC-ROC, breaking ties on F1."""
    return max(results, key=lambda r: (r.roc_auc, r.f1))


def save_champion_config(champion: ModelResult, all_results: List[ModelResult]) -> None:
    """Records which model is the champion, for ml/predict.py to load."""
    config = {
        "champion": champion.name,
        "selected_at": datetime.now(timezone.utc).isoformat(),
        "selection_metric": "roc_auc",
        "models": {r.name: asdict(r) for r in all_results},
    }
    path = os.path.join(MODELS_DIR, "champion_model.json")
    with open(path, "w") as f:
        json.dump(config, f, indent=2)
    logger.info("Champion model: '%s' (roc_auc=%.4f). Config saved to '%s'", champion.name, champion.roc_auc, path)


def run() -> None:
    """Runs the full training pipeline end-to-end."""
    os.makedirs(MODELS_DIR, exist_ok=True)

    df = load_data()
    X_train, X_test, y_train, y_test, imputer = prepare_data(df)

    joblib.dump(imputer, os.path.join(MODELS_DIR, "imputer.joblib"))
    with open(os.path.join(MODELS_DIR, "feature_columns.json"), "w") as f:
        json.dump(FEATURE_COLUMNS, f, indent=2)

    results: List[ModelResult] = []

    xgb_model, xgb_result = train_xgboost(X_train, y_train, X_test, y_test)
    xgb_result.feature_importance = compute_and_save_shap("xgboost", "tree", xgb_model, X_train, X_test)
    results.append(xgb_result)

    cat_model, cat_result = train_catboost(X_train, y_train, X_test, y_test)
    cat_result.feature_importance = compute_and_save_shap("catboost", "tree", cat_model, X_train, X_test)
    results.append(cat_result)

    nn_model, nn_scaler, nn_result = train_pytorch_nn(X_train, y_train, X_test, y_test)
    nn_result.feature_importance = compute_and_save_shap(
        "pytorch_nn", "nn", nn_model, X_train, X_test, scaler=nn_scaler
    )
    results.append(nn_result)

    print_comparison_table(results)

    champion = select_champion(results)
    save_champion_config(champion, results)


def main() -> None:
    try:
        run()
    except Exception:  # noqa: BLE001 - top-level safety net
        logger.exception("Fatal error during training.")
        sys.exit(1)


if __name__ == "__main__":
    main()
