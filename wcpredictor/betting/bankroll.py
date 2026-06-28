"""Bankroll simulation & betting performance metrics.

Given a list of settled bets (stake, decimal odds, win/lose), compute the
metrics a bettor actually cares about: ROI / yield, hit rate, profit, and the
bankroll curve with max drawdown. Works with flat or Kelly staking.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .value import kelly_fraction


def settle(bets: pd.DataFrame, bankroll: float = 100.0,
           staking: str = "flat", flat_stake: float = 1.0,
           kelly_frac: float = 0.25) -> dict:
    """bets needs columns: odds (decimal), won (bool), and for Kelly: model_prob.

    Returns summary metrics + the bankroll curve.
    """
    bank = bankroll
    curve, stakes, profits = [bank], [], []
    for r in bets.itertuples(index=False):
        if staking == "kelly":
            # single source of truth for the Kelly formula
            stake = bank * kelly_fraction(r.model_prob, r.odds, kelly_frac)
        else:
            stake = flat_stake
        stake = min(stake, bank)
        pnl = stake * (r.odds - 1) if r.won else -stake
        bank += pnl
        stakes.append(stake); profits.append(pnl); curve.append(bank)

    staked = float(np.sum(stakes))
    profit = float(np.sum(profits))
    curve = np.array(curve)
    peak = np.maximum.accumulate(curve)
    max_dd = float(np.max((peak - curve) / np.where(peak > 0, peak, 1)))
    wins = int(bets["won"].sum()) if "won" in bets else 0
    return {
        "bets": int(len(bets)),
        "wins": wins,
        "hit_rate": round(wins / len(bets), 4) if len(bets) else 0.0,
        "total_staked": round(staked, 2),
        "profit": round(profit, 2),
        "roi_yield": round(profit / staked, 4) if staked else 0.0,
        "final_bankroll": round(float(bank), 2),
        "max_drawdown": round(max_dd, 4),
        "curve": curve.tolist(),
    }
