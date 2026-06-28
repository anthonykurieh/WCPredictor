"""International Elo ratings, computed from match history.

Follows the World Football Elo conventions: K weighted by match importance and
goal margin, plus a home-advantage term. Used as a strength prior that feeds
the Dixon-Coles attack/defence priors and the tournament simulator.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..data import results

# Tournament importance -> base K (World Football Elo style weights).
_K_BY_TOURNAMENT = {
    "FIFA World Cup": 60,
    "FIFA World Cup qualification": 40,
    "UEFA Euro": 50,
    "Copa América": 50,
    "UEFA Nations League": 40,
    "Confederations Cup": 40,
    "Friendly": 20,
}
_DEFAULT_K = 30
_HOME_ADVANTAGE = 65.0  # Elo points added to the non-neutral home side
_INITIAL = 1500.0


@dataclass
class EloModel:
    ratings: dict[str, float] = field(default_factory=dict)
    history: dict[str, list[tuple[pd.Timestamp, float]]] = field(default_factory=dict)

    def get(self, team: str) -> float:
        return self.ratings.get(team, _INITIAL)

    def _record(self, team: str, date, rating: float) -> None:
        self.ratings[team] = rating
        self.history.setdefault(team, []).append((date, rating))

    def expected(self, home: str, away: str, neutral: bool) -> float:
        """Expected score (win prob proxy) for the home side."""
        ha = 0.0 if neutral else _HOME_ADVANTAGE
        diff = (self.get(home) + ha) - self.get(away)
        return 1.0 / (1.0 + 10 ** (-diff / 400.0))

    def update_one(self, row) -> None:
        home, away = row["home_team"], row["away_team"]
        neutral = bool(row["neutral"])
        exp_home = self.expected(home, away, neutral)
        hs, as_ = int(row["home_score"]), int(row["away_score"])
        result = 1.0 if hs > as_ else 0.0 if hs < as_ else 0.5

        k = _K_BY_TOURNAMENT.get(row["tournament"], _DEFAULT_K)
        # Goal-difference multiplier (World Football Elo).
        gd = abs(hs - as_)
        if gd == 2:
            k *= 1.5
        elif gd == 3:
            k *= 1.75
        elif gd >= 4:
            k *= 1.75 + (gd - 3) / 8.0

        delta = k * (result - exp_home)
        self._record(home, row["date"], self.get(home) + delta)
        self._record(away, row["date"], self.get(away) - delta)


def build(df: pd.DataFrame | None = None) -> EloModel:
    """Run Elo forward over all played matches in chronological order."""
    matches = results.played_matches(df)
    model = EloModel()
    for row in matches.itertuples(index=False):
        model.update_one(row._asdict())
    return model


def ratings_frame(model: EloModel) -> pd.DataFrame:
    return (
        pd.DataFrame({"team": list(model.ratings), "elo": list(model.ratings.values())})
        .sort_values("elo", ascending=False)
        .reset_index(drop=True)
    )
