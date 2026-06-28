"""Extract the WC2026 fixture list (and any other tournament) from results."""
from __future__ import annotations

import pandas as pd

from . import results

WORLD_CUP_2026_SEASON = (pd.Timestamp("2026-06-01"), pd.Timestamp("2026-07-31"))


def world_cup_2026(include_played: bool = True) -> pd.DataFrame:
    """All WC2026 matches: scheduled fixtures + any already-played results.

    Returns columns: date, home_team, away_team, city, country, neutral,
    played, home_score, away_score.
    """
    df = results.load()
    lo, hi = WORLD_CUP_2026_SEASON
    mask = (
        (df["tournament"] == "FIFA World Cup")
        & (df["date"] >= lo)
        & (df["date"] <= hi)
    )
    fx = df.loc[mask].copy()
    if not include_played:
        fx = fx[~fx["played"]]
    cols = [
        "date", "home_team", "away_team", "city", "country",
        "neutral", "played", "home_score", "away_score",
    ]
    return fx[cols].sort_values("date").reset_index(drop=True)


def upcoming(limit: int | None = None) -> pd.DataFrame:
    """WC2026 fixtures not yet played, soonest first."""
    fx = world_cup_2026(include_played=False)
    return fx.head(limit) if limit else fx


def teams() -> list[str]:
    """Distinct teams appearing in WC2026 fixtures."""
    fx = world_cup_2026()
    names = pd.unique(pd.concat([fx["home_team"], fx["away_team"]]))
    return sorted(n for n in names if isinstance(n, str))
