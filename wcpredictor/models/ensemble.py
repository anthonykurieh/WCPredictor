"""Voting ensemble over heterogeneous 1X2 predictors.

Members (deliberately diverse — different inductive biases):
  - Dixon-Coles : score-generating bivariate Poisson  (model-based)
  - Elo         : pairwise strength rating            (rating-based)
  - GradientBoosting / RandomForest / LogisticRegression : learned on features

Two combination techniques are exposed:
  - soft voting       : simple mean of member probabilities
  - weighted voting   : weights ∝ 1 / log-loss from a holdout backtest, so the
                        historically sharper models count for more
A stacking meta-learner is supported via `fit_stacker` for users who want a
learned combiner instead of fixed weights.

Why vote at all: ensembles of decorrelated models reduce variance and usually
beat any single member's log-loss. We verify that in eval/model_compare.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .ml_models import MLModels
from .predict import _elo_1x2
from .predict import Predictor


def _normalise(p) -> tuple[float, float, float]:
    p = np.clip(np.array(p, dtype=float), 1e-9, None)
    p = p / p.sum()
    return float(p[0]), float(p[1]), float(p[2])


@dataclass
class VotingEnsemble:
    predictor: Predictor                 # provides Dixon-Coles + Elo
    ml: MLModels | None = None           # GBM / RF / LogReg
    weights: dict = field(default_factory=dict)   # name -> weight (weighted voting)

    def member_predictions(self, home: str, away: str,
                           neutral: bool = True) -> dict:
        """Each member's (pHome, pDraw, pAway)."""
        out = {}
        pred = self.predictor.predict(home, away, neutral=neutral)
        out["DixonColes"] = _normalise(
            (pred.markets.prob_home, pred.markets.prob_draw, pred.markets.prob_away))
        out["Elo"] = _normalise(_elo_1x2(self.predictor.elo, home, away, neutral))
        if self.ml is not None:
            for name, p in self.ml.all_predictions(home, away, neutral).items():
                out[name] = _normalise(p)
        return out

    def vote(self, home: str, away: str, neutral: bool = True,
             method: str = "weighted") -> dict:
        members = self.member_predictions(home, away, neutral)
        names = list(members)
        mat = np.array([members[n] for n in names])  # (M, 3)

        if method == "soft" or not self.weights:
            combined = mat.mean(axis=0)
        else:
            w = np.array([self.weights.get(n, 1.0) for n in names])
            w = w / w.sum()
            combined = (mat * w[:, None]).sum(axis=0)

        combined = _normalise(combined)
        # simple "hard vote" tally too: which outcome each member favours
        hard = np.bincount([int(np.argmax(members[n])) for n in names], minlength=3)
        return {
            "members": members,
            "ensemble": combined,
            "method": method,
            "weights": {n: round(self.weights.get(n, 1.0), 3) for n in names},
            "hard_votes": {"home": int(hard[0]), "draw": int(hard[1]), "away": int(hard[2])},
            "agreement": float(hard.max() / hard.sum()),
        }

    # --- optional learned combiner -------------------------------------
    def fit_stacker(self, X_meta, y):
        """Train a logistic meta-learner on member probabilities (stacking)."""
        from sklearn.linear_model import LogisticRegression
        self._stacker = LogisticRegression(max_iter=1000)
        self._stacker.fit(X_meta, y)
        return self


def default_weights_from_backtest(metrics: dict) -> dict:
    """weights ∝ 1 / log_loss (sharper models weigh more)."""
    w = {name: 1.0 / max(m.get("log_loss", 1.0), 1e-3) for name, m in metrics.items()}
    total = sum(w.values())
    return {k: v / total for k, v in w.items()}
