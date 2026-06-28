"""Bet log — record placed bets and track real results.

The only honest way to know if the model's picks are profitable is to log them
and settle them against outcomes. This persists bets to a CSV and computes the
running ROI / yield / bankroll curve via the bankroll simulator.
"""
from __future__ import annotations

import pandas as pd

from .. import config
from . import bankroll

_PATH = config.CACHE / "bet_log.csv"
_COLS = ["date", "match", "market", "selection", "odds", "model_prob",
         "stake", "result"]   # result ∈ pending | win | loss | void


def load() -> pd.DataFrame:
    if _PATH.exists():
        return pd.read_csv(_PATH)
    return pd.DataFrame(columns=_COLS)


def add(rows: list[dict]) -> None:
    df = load()
    add_df = pd.DataFrame(rows)
    for c in _COLS:
        if c not in add_df:
            add_df[c] = "pending" if c == "result" else None
    out = pd.concat([df, add_df[_COLS]], ignore_index=True)
    out.to_csv(_PATH, index=False)


def save(df: pd.DataFrame) -> None:
    df[_COLS].to_csv(_PATH, index=False)


def performance() -> dict:
    """ROI / yield / bankroll metrics over the settled bets."""
    df = load()
    settled = df[df["result"].isin(["win", "loss"])].copy()
    if settled.empty:
        return {"settled": 0}
    settled["won"] = settled["result"] == "win"
    settled["odds"] = settled["odds"].astype(float)
    settled["model_prob"] = settled["model_prob"].astype(float)
    # use the staked amounts actually recorded
    bank0 = 1000.0
    bank = bank0
    curve = [bank]
    staked = profit = wins = 0.0
    for r in settled.itertuples(index=False):
        stake = float(r.stake) if pd.notna(r.stake) else 0.0
        pnl = stake * (r.odds - 1) if r.won else -stake
        bank += pnl; staked += stake; profit += pnl; wins += int(r.won)
        curve.append(bank)
    return {
        "settled": int(len(settled)),
        "wins": int(wins),
        "hit_rate": round(wins / len(settled), 4),
        "staked": round(staked, 2),
        "profit": round(profit, 2),
        "roi_yield": round(profit / staked, 4) if staked else 0.0,
        "curve": curve,
    }
