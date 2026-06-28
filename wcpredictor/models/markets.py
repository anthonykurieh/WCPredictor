"""Derive every betting market from a Dixon-Coles scoreline matrix.

Because the score matrix is a full joint distribution over (home_goals,
away_goals), all markets are internally consistent — 1X2, exact score,
over/under, BTTS, double chance, and Asian handicaps all come from summing
the right cells.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class MatchMarkets:
    home: str
    away: str
    neutral: bool
    exp_home_goals: float
    exp_away_goals: float
    prob_home: float          # 1X2
    prob_draw: float
    prob_away: float
    top_scores: list[tuple[str, float]]   # most likely exact scores
    over_under: dict[str, dict[str, float]]  # {"2.5": {"over":.., "under":..}}
    btts_yes: float
    btts_no: float
    matrix: np.ndarray = field(repr=False, default=None)

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d.pop("matrix", None)
        return d


def _exact_scores(m: np.ndarray, top: int = 6) -> list[tuple[str, float]]:
    flat = [(f"{i}-{j}", float(m[i, j])) for i in range(m.shape[0]) for j in range(m.shape[1])]
    flat.sort(key=lambda x: x[1], reverse=True)
    return flat[:top]


def _over_under(m: np.ndarray, lines=(1.5, 2.5, 3.5)) -> dict:
    i = np.arange(m.shape[0])[:, None]
    j = np.arange(m.shape[1])[None, :]
    totals = i + j
    out = {}
    for line in lines:
        over = float(m[totals > line].sum())
        out[str(line)] = {"over": over, "under": 1.0 - over}
    return out


def from_matrix(home: str, away: str, neutral: bool, m: np.ndarray,
                exp_home: float, exp_away: float) -> MatchMarkets:
    home_win = float(np.tril(m, -1).sum())  # home_goals > away_goals
    draw = float(np.trace(m))
    away_win = float(np.triu(m, 1).sum())

    # BTTS: both score >= 1  -> exclude row 0 and col 0.
    btts_yes = float(m[1:, 1:].sum())

    return MatchMarkets(
        home=home, away=away, neutral=neutral,
        exp_home_goals=exp_home, exp_away_goals=exp_away,
        prob_home=home_win, prob_draw=draw, prob_away=away_win,
        top_scores=_exact_scores(m),
        over_under=_over_under(m),
        btts_yes=btts_yes, btts_no=1.0 - btts_yes,
        matrix=m,
    )
