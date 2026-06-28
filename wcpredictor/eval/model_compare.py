"""Per-model holdout comparison — which models are sharp, and how to weight them.

Fits every member (Dixon-Coles, Elo, and the three ML classifiers) strictly on
pre-cutoff data, scores them on the following window, and also scores the soft
and weighted-voting ensembles. Returns a leaderboard (log-loss / Brier /
accuracy) plus the inverse-log-loss weights the live ensemble uses. No leakage:
ML inference state is rebuilt from the train slice only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data import results
from ..features import elo as elo_mod
from ..features.build import FEATURE_COLS, FeatureState
from ..models import dixon_coles, ml_models
from ..models.ensemble import VotingEnsemble, default_weights_from_backtest
from ..models.ml_models import MLModels, _aligned_proba
from ..models.predict import Predictor, _elo_1x2


def _metrics(probs: np.ndarray, ys: np.ndarray) -> dict:
    p = np.clip(probs, 1e-12, 1)
    n = len(ys)
    onehot = np.zeros_like(p); onehot[np.arange(n), ys] = 1
    return {
        "log_loss": round(float(-np.mean(np.log(p[np.arange(n), ys]))), 4),
        "brier": round(float(np.mean(np.sum((p - onehot) ** 2, axis=1))), 4),
        "accuracy": round(float(np.mean(np.argmax(p, axis=1) == ys)), 4),
    }


def run(cutoff: str = "2022-06-01", window_years: float = 2.0) -> dict:
    df = results.played_matches()
    cut = pd.Timestamp(cutoff)
    end = cut + pd.DateOffset(years=window_years)
    train = df[df["date"] < cut]
    test = df[(df["date"] >= cut) & (df["date"] < end)]

    # Fit all members on the train slice only.
    dc = dixon_coles.fit(train, as_of=cut - pd.Timedelta(days=1))
    elo = elo_mod.build(train)
    predictor = Predictor(dc, elo)
    ml = ml_models.train(train, min_year=cut.year - 16)

    # Rebuild ML inference state from train only (no look-ahead).
    state = FeatureState()
    for r in results.played_matches(train).itertuples(index=False):
        state.update(r._asdict())
    ml.state = state

    known = set(dc.teams)
    member_names = ["DixonColes", "Elo", "GradientBoosting", "RandomForest", "LogisticRegression"]
    preds = {m: [] for m in member_names}
    ys = []

    for r in test.itertuples(index=False):
        if r.home_team not in known or r.away_team not in known:
            continue
        neutral = bool(r.neutral)
        p = predictor.predict(r.home_team, r.away_team, neutral=neutral)
        preds["DixonColes"].append((p.markets.prob_home, p.markets.prob_draw, p.markets.prob_away))
        preds["Elo"].append(_elo_1x2(elo, r.home_team, r.away_team, neutral))
        # pass the real match date so home_rest/away_rest match the training
        # feature distribution (omitting it defaults rest to a constant 7).
        feats = pd.DataFrame([state.features(r.home_team, r.away_team, neutral, r.date)],
                             columns=FEATURE_COLS)
        for name in ("GradientBoosting", "RandomForest", "LogisticRegression"):
            preds[name].append(tuple(_aligned_proba(ml.models[name], feats)[0]))
        ys.append(0 if r.home_score > r.away_score else 1 if r.home_score == r.away_score else 2)

    ys = np.array(ys)
    leaderboard = {name: _metrics(np.array(preds[name]), ys) for name in member_names}

    # Ensembles.
    weights = default_weights_from_backtest(leaderboard)
    mats = {n: np.array(preds[n]) for n in member_names}
    soft = np.mean([mats[n] for n in member_names], axis=0)
    wvec = np.array([weights[n] for n in member_names])
    weighted = sum(mats[n] * weights[n] for n in member_names)
    leaderboard["Ensemble (soft)"] = _metrics(soft, ys)
    leaderboard["Ensemble (weighted)"] = _metrics(weighted, ys)

    # rank by log-loss
    board = (pd.DataFrame(leaderboard).T
             .sort_values("log_loss").reset_index(names="model"))
    return {
        "cutoff": cutoff, "n_matches": int(len(ys)),
        "leaderboard": board.to_dict(orient="records"),
        "weights": {k: round(v, 4) for k, v in weights.items()},
    }
