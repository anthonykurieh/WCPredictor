"""Dixon-Coles bivariate-Poisson goals model (Dixon & Coles, 1997).

This is the core score engine. Each team gets an attack and defence rating.
Expected goals for a match are:

    log(lambda_home) = mu + home_adv + attack[home] - defence[away]
    log(lambda_away) = mu        + attack[away] - defence[home]

Goals are Poisson, with the Dixon-Coles low-score dependence correction (tau)
that fixes the 0-0/1-0/0-1/1-1 cells where independence underestimates draws.
Matches are time-weighted (exponential decay) and importance-weighted so recent,
competitive games dominate. From the fitted lambdas we build the full PxP
scoreline probability matrix, which yields 1X2, exact score, over/under, BTTS,
and Asian-handicap probabilities — all internally consistent.

References:
  Dixon & Coles (1997), "Modelling Association Football Scores and
  Inefficiencies in the Football Betting Market", JRSS-C.
  Maher (1982); Karlis & Ntzoufras (2003).
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

from .. import config
from ..data import results

_MODEL_FILE = config.MODEL_CACHE / "dixon_coles.pkl"


def _tau(hs, as_, lam, mu, rho):
    """Dixon-Coles low-score correction factor."""
    hs = np.asarray(hs)
    as_ = np.asarray(as_)
    out = np.ones_like(lam, dtype=float)
    out = np.where((hs == 0) & (as_ == 0), 1.0 - lam * mu * rho, out)
    out = np.where((hs == 0) & (as_ == 1), 1.0 + lam * rho, out)
    out = np.where((hs == 1) & (as_ == 0), 1.0 + mu * rho, out)
    out = np.where((hs == 1) & (as_ == 1), 1.0 - rho, out)
    return out


@dataclass
class DixonColes:
    teams: list[str]
    attack: dict[str, float]
    defence: dict[str, float]
    home_adv: float
    intercept: float
    rho: float
    fitted_through: pd.Timestamp

    # --- core: expected goals + scoreline matrix ------------------------
    def _lambdas(self, home: str, away: str, neutral: bool) -> tuple[float, float]:
        ha = 0.0 if neutral else self.home_adv
        a_h = self.attack.get(home, 0.0)
        d_h = self.defence.get(home, 0.0)
        a_a = self.attack.get(away, 0.0)
        d_a = self.defence.get(away, 0.0)
        lam = np.exp(self.intercept + ha + a_h - d_a)   # home xG
        mu = np.exp(self.intercept + a_a - d_h)          # away xG
        return float(lam), float(mu)

    def score_matrix(self, home: str, away: str, neutral: bool = True,
                     max_goals: int | None = None) -> np.ndarray:
        """P(home=i, away=j) for i,j in 0..max_goals. Rows=home, cols=away."""
        max_goals = max_goals or config.MAX_GOALS
        lam, mu = self._lambdas(home, away, neutral)
        h = poisson.pmf(np.arange(max_goals + 1), lam)
        a = poisson.pmf(np.arange(max_goals + 1), mu)
        m = np.outer(h, a)
        # Apply DC correction to the four low-score cells. tau stays positive for
        # all realistic lambda/mu (with the fitted rho ~= -0.04, min tau ~= 0.87
        # across every WC matchup), but clip as a safety net so an extreme
        # mismatch can never produce a negative probability cell.
        for i in (0, 1):
            for j in (0, 1):
                m[i, j] *= max(float(_tau(i, j, lam, mu, self.rho)), 1e-9)
        m /= m.sum()  # renormalise
        return m

    def expected_goals(self, home: str, away: str, neutral: bool = True):
        return self._lambdas(home, away, neutral)

    def save(self, path=None) -> None:
        with open(path or _MODEL_FILE, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path=None) -> "DixonColes":
        with open(path or _MODEL_FILE, "rb") as f:
            return pickle.load(f)


# --- fitting -------------------------------------------------------------
def _time_weights(dates: pd.Series, as_of: pd.Timestamp) -> np.ndarray:
    age_days = (as_of - dates).dt.total_seconds().to_numpy() / 86400.0
    decay = np.log(2) / config.HALF_LIFE_DAYS
    return np.exp(-decay * np.clip(age_days, 0, None))


def fit(df: pd.DataFrame | None = None, as_of: pd.Timestamp | None = None) -> DixonColes:
    """Fit Dixon-Coles by weighted maximum likelihood."""
    matches = results.played_matches(df)
    as_of = as_of or matches["date"].max()
    cutoff = as_of - pd.DateOffset(years=config.TRAIN_WINDOW_YEARS)
    matches = matches[(matches["date"] >= cutoff) & (matches["date"] <= as_of)].copy()

    teams = sorted(set(matches["home_team"]) | set(matches["away_team"]))
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)

    hs = matches["home_score"].to_numpy()
    as_ = matches["away_score"].to_numpy()
    hi = matches["home_team"].map(idx).to_numpy()
    ai = matches["away_team"].map(idx).to_numpy()
    neutral = matches["neutral"].to_numpy()
    weights = _time_weights(matches["date"], as_of) * matches["comp_weight"].to_numpy()

    # Param vector: [attack(n), defence(n), home_adv, intercept, rho]
    # attack/defence sum-to-zero handled via soft penalty for identifiability.
    def unpack(p):
        atk = p[:n]
        dfc = p[n:2 * n]
        return atk, dfc, p[2 * n], p[2 * n + 1], p[2 * n + 2]

    def neg_loglik(p):
        atk, dfc, ha, inter, rho = unpack(p)
        ha_term = np.where(neutral, 0.0, ha)
        log_lam = inter + ha_term + atk[hi] - dfc[ai]
        log_mu = inter + atk[ai] - dfc[hi]
        lam = np.exp(np.clip(log_lam, -5, 5))
        mu = np.exp(np.clip(log_mu, -5, 5))
        tau = _tau(hs, as_, lam, mu, rho)
        tau = np.clip(tau, 1e-9, None)
        ll = (
            np.log(tau)
            + hs * np.log(lam) - lam
            + as_ * np.log(mu) - mu
        )
        # identifiability: keep mean attack/defence at zero
        penalty = 1e3 * (atk.mean() ** 2 + dfc.mean() ** 2)
        return -np.sum(weights * ll) + penalty

    x0 = np.concatenate([
        np.zeros(n), np.zeros(n), [0.25], [0.0], [-0.05],
    ])
    bounds = [(-3, 3)] * (2 * n) + [(-1, 1.5), (-2, 2), (-0.2, 0.2)]
    res = minimize(neg_loglik, x0, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 500, "ftol": 1e-7})

    atk, dfc, ha, inter, rho = unpack(res.x)
    return DixonColes(
        teams=teams,
        attack={t: float(atk[i]) for t, i in idx.items()},
        defence={t: float(dfc[i]) for t, i in idx.items()},
        home_adv=float(ha),
        intercept=float(inter),
        rho=float(rho),
        fitted_through=as_of,
    )
