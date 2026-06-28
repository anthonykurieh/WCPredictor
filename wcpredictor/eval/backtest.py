"""Backtesting & calibration — is the model actually any good?

Holdout evaluation: fit Dixon-Coles + Elo on everything before a cutoff date,
then score every international match in the following window. We report the
standard probabilistic metrics (log-loss, Brier, accuracy, calibration) for the
1X2 market and compare against a naive base-rate baseline. Lower log-loss /
Brier is better; the model should beat the baseline.

For a market comparison ("can we beat the closing line"), wire historical odds
into `market_logloss` — left as a hook since free historical odds are sparse.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data import results
from ..features import elo as elo_mod
from ..models import dixon_coles
from ..models.predict import Predictor


def _outcome(hs: int, as_: int) -> int:
    return 0 if hs > as_ else 1 if hs == as_ else 2  # home / draw / away


def run(cutoff: str = "2022-01-01", window_years: float = 2.0,
        min_date: str | None = None) -> dict:
    df = results.played_matches()
    cutoff_ts = pd.Timestamp(cutoff)
    end_ts = cutoff_ts + pd.DateOffset(years=window_years)

    train = df[df["date"] < cutoff_ts]
    test = df[(df["date"] >= cutoff_ts) & (df["date"] < end_ts)].copy()
    if min_date:
        test = test[test["date"] >= pd.Timestamp(min_date)]

    # Fit strictly on pre-cutoff data (no leakage).
    dc = dixon_coles.fit(train, as_of=cutoff_ts - pd.Timedelta(days=1))
    elo = elo_mod.build(train)
    predictor = Predictor(dc, elo)

    known = set(dc.teams)
    base_rates = _base_rates(train)

    rows = []
    for r in test.itertuples(index=False):
        if r.home_team not in known or r.away_team not in known:
            continue
        pred = predictor.predict(r.home_team, r.away_team, neutral=bool(r.neutral))
        p = np.array(pred.blended_1x2)
        y = _outcome(int(r.home_score), int(r.away_score))
        rows.append((p, base_rates, y, pred.markets.top_scores[0][0],
                     f"{int(r.home_score)}-{int(r.away_score)}"))

    if not rows:
        return {"error": "no eligible test matches"}

    probs = np.array([r[0] for r in rows])
    base = np.array([r[1] for r in rows])
    ys = np.array([r[2] for r in rows])
    exact_hit = np.mean([r[3] == r[4] for r in rows])

    return {
        "cutoff": cutoff,
        "n_matches": len(rows),
        "model": _metrics(probs, ys),
        "baseline_base_rate": _metrics(base, ys),
        "exact_score_top1_accuracy": round(float(exact_hit), 4),
        "calibration": _calibration(probs, ys),
    }


def _base_rates(train: pd.DataFrame) -> np.ndarray:
    if len(train) == 0:
        return np.array([1 / 3, 1 / 3, 1 / 3])  # uniform prior on empty train
    ys = [_outcome(int(h), int(a))
          for h, a in zip(train["home_score"], train["away_score"])]
    counts = np.bincount(ys, minlength=3).astype(float)
    return counts / counts.sum()


def _metrics(probs: np.ndarray, ys: np.ndarray) -> dict:
    eps = 1e-12
    p = np.clip(probs, eps, 1)
    n = len(ys)
    onehot = np.zeros_like(p)
    onehot[np.arange(n), ys] = 1
    logloss = -np.mean(np.log(p[np.arange(n), ys]))
    brier = np.mean(np.sum((p - onehot) ** 2, axis=1))
    acc = np.mean(np.argmax(p, axis=1) == ys)
    return {"log_loss": round(float(logloss), 4),
            "brier": round(float(brier), 4),
            "accuracy": round(float(acc), 4)}


def _calibration(probs: np.ndarray, ys: np.ndarray, bins: int = 10) -> list:
    """Reliability of the favourite's probability vs realised win rate."""
    fav = np.argmax(probs, axis=1)
    conf = probs[np.arange(len(ys)), fav]
    hit = (fav == ys).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for i in range(bins):
        # include conf == 1.0 in the final bin so binning is exhaustive
        hi_op = (conf <= edges[i + 1]) if i == bins - 1 else (conf < edges[i + 1])
        mask = (conf >= edges[i]) & hi_op
        if mask.sum() == 0:
            continue
        out.append({"bin": f"{edges[i]:.1f}-{edges[i+1]:.1f}",
                    "n": int(mask.sum()),
                    "predicted": round(float(conf[mask].mean()), 3),
                    "actual": round(float(hit[mask].mean()), 3)})
    return out
