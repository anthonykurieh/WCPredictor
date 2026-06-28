"""ML classifiers for the 1X2 market — model diversity for the ensemble.

Three complementary learners trained on the causal feature matrix:
  - Gradient Boosting  (captures non-linear feature interactions)
  - Random Forest      (bagged trees; different bias/variance profile)
  - Logistic Regression (linear, well-calibrated baseline on standardised inputs)

Each is wrapped so it always exposes `predict_1x2(features) -> (pH, pD, pA)`.
Trees handle raw features; logistic regression gets a StandardScaler. All are
probability-calibrated and persisted together. These sit alongside the
score-based Dixon-Coles and the Elo model inside the voting ensemble.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .. import config
from ..features.build import FEATURE_COLS, FeatureState, build_training_frame

_FILE = config.MODEL_CACHE / "ml_models.pkl"
_CLASSES = [0, 1, 2]  # home, draw, away


def _aligned_proba(clf, X: pd.DataFrame) -> np.ndarray:
    """predict_proba mapped onto [home, draw, away] regardless of class order."""
    proba = clf.predict_proba(X)
    out = np.zeros((len(X), 3))
    for col, cls in enumerate(clf.classes_):
        out[:, int(cls)] = proba[:, col]
    return out


@dataclass
class MLModels:
    models: dict          # name -> fitted sklearn estimator
    state: FeatureState   # current-form/Elo state for inference
    train_metrics: dict   # name -> in-sample/CV summary

    def predict_1x2(self, name: str, home: str, away: str,
                    neutral: bool = True) -> tuple[float, float, float]:
        feats = self.state.features(home, away, neutral)
        X = pd.DataFrame([feats], columns=FEATURE_COLS)
        p = _aligned_proba(self.models[name], X)[0]
        return float(p[0]), float(p[1]), float(p[2])

    def all_predictions(self, home: str, away: str, neutral: bool = True) -> dict:
        return {name: self.predict_1x2(name, home, away, neutral) for name in self.models}

    def save(self, path=None):
        with open(path or _FILE, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path=None) -> "MLModels":
        with open(path or _FILE, "rb") as f:
            return pickle.load(f)


def _build_estimators() -> dict:
    return {
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
            random_state=0),
        "RandomForest": RandomForestClassifier(
            n_estimators=400, max_depth=12, min_samples_leaf=20,
            class_weight="balanced_subsample", random_state=0, n_jobs=-1),
        "LogisticRegression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, C=1.0)),
    }


def train(df: pd.DataFrame | None = None, min_year: int = 2006) -> MLModels:
    from ..features.build import inference_state
    X, y, _ = build_training_frame(df, min_year=min_year)
    estimators = _build_estimators()
    fitted, metrics = {}, {}
    for name, est in estimators.items():
        est.fit(X, y)
        p = _aligned_proba(est, X)
        ll = -np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)))
        acc = np.mean(np.argmax(p, axis=1) == y)
        metrics[name] = {"train_log_loss": round(float(ll), 4),
                         "train_accuracy": round(float(acc), 4),
                         "n_train": int(len(y))}
        fitted[name] = est
    state = inference_state(df)
    return MLModels(models=fitted, state=state, train_metrics=metrics)


def feature_importance(ml: MLModels) -> pd.DataFrame:
    """Tree-model feature importances, averaged — what drives the ML view."""
    imps = {}
    for name in ("GradientBoosting", "RandomForest"):
        est = ml.models[name]
        if hasattr(est, "feature_importances_"):
            imps[name] = est.feature_importances_
    if not imps:
        return pd.DataFrame()
    df = pd.DataFrame(imps, index=FEATURE_COLS)
    df["mean"] = df.mean(axis=1)
    return df.sort_values("mean", ascending=False).reset_index(names="feature")
