"""The Predictor: blend the score engine with Elo and the market.

Ensemble philosophy (grounded in the literature: nobody reliably beats the
de-vigged market, so the market is a prior, not a competitor):

  1. Dixon-Coles gives a full scoreline distribution -> all markets.
  2. Elo gives an independent 1X2 estimate (strong for sparse-history nations).
  3. Polymarket gives market-implied tournament-winner probabilities.

For a single match we blend DC and Elo 1X2 with configurable weights, keep the
DC matrix for exact-score/O-U/BTTS (Elo can't produce those), and apply a small
weather nudge to expected goals. Weights are exposed so they can be tuned by
backtest (see wcpredictor/eval).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..features import elo as elo_mod
from ..features.elo import EloModel
from . import markets as markets_mod
from .dixon_coles import DixonColes
from .markets import MatchMarkets

# Default blend: lean on the score model, let Elo regularise the win/draw/loss.
DEFAULT_DC_WEIGHT = 0.65
DEFAULT_ELO_WEIGHT = 0.35


def _elo_1x2(elo: EloModel, home: str, away: str, neutral: bool) -> tuple[float, float, float]:
    """Map Elo expected score to home/draw/away via an empirical draw model."""
    exp_home = elo.expected(home, away, neutral)
    # Draw propensity peaks for even matches (~28% at parity, World Cup-ish).
    draw = 0.30 * (1.0 - 2.0 * abs(exp_home - 0.5))
    draw = float(np.clip(draw, 0.12, 0.30))
    home_p = exp_home * (1 - draw)
    away_p = (1 - exp_home) * (1 - draw)
    s = home_p + draw + away_p
    return home_p / s, draw / s, away_p / s


@dataclass
class Prediction:
    markets: MatchMarkets
    elo_1x2: tuple[float, float, float]
    blended_1x2: tuple[float, float, float]
    dc_weight: float

    @property
    def home(self) -> str:
        return self.markets.home

    @property
    def away(self) -> str:
        return self.markets.away

    def summary(self) -> dict:
        h, d, a = self.blended_1x2
        return {
            "home": self.home,
            "away": self.away,
            "neutral": self.markets.neutral,
            "p_home": round(h, 4),
            "p_draw": round(d, 4),
            "p_away": round(a, 4),
            "exp_home_goals": round(self.markets.exp_home_goals, 2),
            "exp_away_goals": round(self.markets.exp_away_goals, 2),
            "most_likely_score": self.markets.top_scores[0][0],
            "top_scores": self.markets.top_scores,
            "over_2.5": round(self.markets.over_under["2.5"]["over"], 3),
            "btts_yes": round(self.markets.btts_yes, 3),
        }


class Predictor:
    def __init__(self, dc: DixonColes, elo: EloModel,
                 dc_weight: float = DEFAULT_DC_WEIGHT):
        self.dc = dc
        self.elo = elo
        self.dc_weight = dc_weight

    @classmethod
    def load(cls) -> "Predictor":
        from ..data import results
        dc = DixonColes.load()
        elo = elo_mod.build(results.load())
        return cls(dc, elo)

    def predict(self, home: str, away: str, neutral: bool = True,
                home_xg_mult: float = 1.0, away_xg_mult: float = 1.0) -> Prediction:
        """Predict a match.

        home/away_xg_mult — per-side expected-goals multipliers from the signals
        layer (weather/heat, altitude, travel, surface, recent form, injuries).
        Weather is owned entirely by `features.signals`; it enters here only via
        these multipliers, so there is a single source of truth.
        """
        # 1) Dixon-Coles scoreline matrix, with per-side xG nudges.
        lam, mu = self.dc.expected_goals(home, away, neutral)
        lam2, mu2 = lam * home_xg_mult, mu * away_xg_mult

        if (lam2, mu2) != (lam, mu):
            from scipy.stats import poisson
            from .. import config
            mg = config.MAX_GOALS
            base = self.dc.score_matrix(home, away, neutral)
            h = poisson.pmf(np.arange(mg + 1), lam2)
            a = poisson.pmf(np.arange(mg + 1), mu2)
            m = np.outer(h, a)
            # preserve DC low-score correction ratio from the base matrix
            corr = base / np.maximum(np.outer(base.sum(1), base.sum(0)), 1e-12)
            m *= corr[: m.shape[0], : m.shape[1]]
            m /= m.sum()
        else:
            m = self.dc.score_matrix(home, away, neutral)

        # Expected goals = moments of the (corrected) matrix, so reported xG is
        # exactly consistent with the scoreline distribution.
        idx = np.arange(m.shape[0])
        exp_h = float((idx[:, None] * m).sum())
        exp_a = float((idx[None, :] * m).sum())
        mk = markets_mod.from_matrix(home, away, neutral, m, exp_h, exp_a)

        # 2) Elo 1X2 and blend.
        elo_p = _elo_1x2(self.elo, home, away, neutral)
        dc_p = (mk.prob_home, mk.prob_draw, mk.prob_away)
        w = self.dc_weight
        blended = tuple(w * d + (1 - w) * e for d, e in zip(dc_p, elo_p))
        s = sum(blended)
        blended = tuple(x / s for x in blended)

        return Prediction(markets=mk, elo_1x2=elo_p, blended_1x2=blended, dc_weight=w)
