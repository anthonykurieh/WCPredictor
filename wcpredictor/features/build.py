"""Causal feature matrix for ML models — strictly point-in-time, no leakage.

We replay every international match in chronological order, and for each match
emit features known *before kick-off only*: the running Elo of each side, their
recent form (rolling goals for/against and points over the last K matches), days
of rest, and the neutral-venue flag. The label is the 1X2 outcome.

Because the pass is sequential and every feature uses only prior matches, the
resulting table can train classifiers without look-ahead bias. The same feature
construction is reused at inference time for upcoming fixtures.
"""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
import pandas as pd

from ..data import results
from ..features.elo import EloModel

FORM_WINDOW = 6


def _new_form_deque() -> deque:
    """Module-level factory so FeatureState stays picklable (lambdas don't)."""
    return deque(maxlen=FORM_WINDOW)

FEATURE_COLS = [
    "elo_home", "elo_away", "elo_diff", "neutral",
    "home_form_pts", "away_form_pts", "form_pts_diff",
    "home_gf", "home_ga", "away_gf", "away_ga",
    "gf_diff", "ga_diff", "home_rest", "away_rest",
]


def _form(dq: deque) -> tuple[float, float, float]:
    """(avg points, avg goals for, avg goals against) over the window."""
    if not dq:
        return 1.0, 1.0, 1.0  # neutral priors
    pts = np.mean([d[0] for d in dq])
    gf = np.mean([d[1] for d in dq])
    ga = np.mean([d[2] for d in dq])
    return float(pts), float(gf), float(ga)


class FeatureState:
    """Maintains the running state needed to featurise any (home, away) pair."""

    def __init__(self):
        self.elo = EloModel()
        self.form: dict[str, deque] = defaultdict(_new_form_deque)
        self.last_date: dict[str, pd.Timestamp] = {}

    def features(self, home: str, away: str, neutral: bool,
                 date: pd.Timestamp | None = None) -> dict:
        eh, ea = self.elo.get(home), self.elo.get(away)
        hp, hgf, hga = _form(self.form[home])
        ap, agf, aga = _form(self.form[away])
        hr = (date - self.last_date[home]).days if date and home in self.last_date else 7
        ar = (date - self.last_date[away]).days if date and away in self.last_date else 7
        return {
            "elo_home": eh, "elo_away": ea, "elo_diff": eh - ea,
            "neutral": int(neutral),
            "home_form_pts": hp, "away_form_pts": ap, "form_pts_diff": hp - ap,
            "home_gf": hgf, "home_ga": hga, "away_gf": agf, "away_ga": aga,
            "gf_diff": hgf - agf, "ga_diff": hga - aga,
            "home_rest": float(min(hr, 30)), "away_rest": float(min(ar, 30)),
        }

    def update(self, row) -> None:
        home, away = row["home_team"], row["away_team"]
        hs, as_ = int(row["home_score"]), int(row["away_score"])
        self.elo.update_one(row)
        hp = 3 if hs > as_ else 1 if hs == as_ else 0
        ap = 3 if as_ > hs else 1 if hs == as_ else 0
        self.form[home].append((hp, hs, as_))
        self.form[away].append((ap, as_, hs))
        self.last_date[home] = row["date"]
        self.last_date[away] = row["date"]


def build_training_frame(df: pd.DataFrame | None = None,
                         min_year: int = 2006) -> tuple[pd.DataFrame, np.ndarray, FeatureState]:
    """Return (features, labels, final_state). Labels: 0 home / 1 draw / 2 away."""
    matches = results.played_matches(df)
    state = FeatureState()
    rows, labels = [], []
    for r in matches.itertuples(index=False):
        d = r._asdict()
        feats = state.features(d["home_team"], d["away_team"], bool(d["neutral"]), d["date"])
        if d["date"].year >= min_year:
            rows.append(feats)
            hs, as_ = int(d["home_score"]), int(d["away_score"])
            labels.append(0 if hs > as_ else 1 if hs == as_ else 2)
        state.update(d)
    X = pd.DataFrame(rows, columns=FEATURE_COLS)
    return X, np.array(labels), state


def inference_state(df: pd.DataFrame | None = None) -> FeatureState:
    """Replay ALL history so the state reflects current Elo + latest form."""
    matches = results.played_matches(df)
    state = FeatureState()
    for r in matches.itertuples(index=False):
        state.update(r._asdict())
    return state
