"""Odds math — the betting-side fundamentals.

Conversions between odds formats and probability, plus margin (vig/overround)
removal so a bookmaker's prices can be turned into *fair* implied probabilities
to compare against the model. De-vig methods:
  - multiplicative (proportional) — simple, the default
  - Shin — accounts for informed money; gives favourites a touch more weight
"""
from __future__ import annotations

import numpy as np


# --- format conversions --------------------------------------------------
def decimal_to_prob(odds: float) -> float:
    return 1.0 / odds if odds > 0 else 0.0


def prob_to_decimal(p: float) -> float:
    return float("inf") if p <= 0 else 1.0 / p


def american_to_decimal(american: float) -> float:
    return 1 + american / 100.0 if american > 0 else 1 + 100.0 / abs(american)


def decimal_to_american(dec: float) -> float:
    return (dec - 1) * 100 if dec >= 2 else -100 / (dec - 1)


def fractional_to_decimal(num: float, den: float) -> float:
    return 1 + num / den


# --- margin / overround --------------------------------------------------
def overround(decimal_odds: list[float]) -> float:
    """Bookmaker margin: sum of raw implied probs minus 1 (e.g. 0.05 = 5% vig)."""
    return sum(1.0 / o for o in decimal_odds) - 1.0


def remove_vig(decimal_odds: list[float], method: str = "multiplicative") -> list[float]:
    """Return fair (no-vig) probabilities that sum to 1."""
    raw = np.array([1.0 / o for o in decimal_odds], dtype=float)
    if method == "shin":
        return _shin(raw).tolist()
    return (raw / raw.sum()).tolist()


def _shin(raw: np.ndarray) -> np.ndarray:
    """Shin (1992) de-vig — solves for the insider-trading proportion z."""
    book = raw.sum()
    z = 0.0
    for _ in range(100):
        s = np.sqrt(z ** 2 + 4 * (1 - z) * raw ** 2 / book)
        znew = (s.sum() - 2) / (len(raw) - 2) if len(raw) > 2 else 0.0
        znew = float(np.clip(znew, 0, 0.2))
        if abs(znew - z) < 1e-9:
            z = znew
            break
        z = znew
    fair = (np.sqrt(z ** 2 + 4 * (1 - z) * raw ** 2 / book) - z) / (2 * (1 - z))
    return fair / fair.sum()


def fair_odds(p: float) -> float:
    """Fair decimal odds for a true probability (no margin)."""
    return prob_to_decimal(p)
