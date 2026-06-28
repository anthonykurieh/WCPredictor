"""Load and cache the international results dataset.

This single source gives us (a) ~150 years of international match results to
train on and (b) the already-scheduled WC2026 fixtures with venue + neutral
flag. We cache locally so repeated runs are fast and work offline.
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

from .. import config

_CACHE_FILE = config.CACHE / "international_results.csv"
_CACHE_TTL_SECONDS = 6 * 3600  # refresh at most every 6h


def _is_fresh(path: Path) -> bool:
    return path.exists() and (time.time() - path.stat().st_mtime) < _CACHE_TTL_SECONDS


def download(force: bool = False) -> Path:
    """Fetch results.csv into the cache. Falls back to stale cache on error."""
    if _is_fresh(_CACHE_FILE) and not force:
        return _CACHE_FILE
    try:
        resp = requests.get(config.RESULTS_URL, timeout=30)
        resp.raise_for_status()
        _CACHE_FILE.write_bytes(resp.content)
    except requests.RequestException:
        if _CACHE_FILE.exists():
            return _CACHE_FILE  # offline: use what we have
        raise
    return _CACHE_FILE


def load(force_download: bool = False) -> pd.DataFrame:
    """Return the full results frame with parsed dtypes.

    Columns: date, home_team, away_team, home_score, away_score, tournament,
    city, country, neutral, played (bool), comp_weight (float).
    """
    path = download(force=force_download)
    df = pd.read_csv(path, parse_dates=["date"], na_values=["NA"])
    df["neutral"] = df["neutral"].astype(str).str.upper().eq("TRUE")
    df["home_team"] = df["home_team"].map(normalize_team)
    df["away_team"] = df["away_team"].map(normalize_team)
    # A fixture is "played" once it has a numeric score.
    df["played"] = df["home_score"].notna() & df["away_score"].notna()
    df["comp_weight"] = df["tournament"].map(
        lambda t: config.COMPETITION_WEIGHTS.get(t, config.DEFAULT_COMPETITION_WEIGHT)
    )
    return df.sort_values("date").reset_index(drop=True)


def played_matches(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Only matches with a final score (training data)."""
    df = load() if df is None else df
    out = df[df["played"]].copy()
    out["home_score"] = out["home_score"].astype(int)
    out["away_score"] = out["away_score"].astype(int)
    return out


# --- Team-name normalisation --------------------------------------------
# Different sources spell nations differently (Polymarket, odds feeds, news).
# Keep a canonical name so joins line up. The results dataset is our canon.
_ALIASES = {
    "USA": "United States",
    "US": "United States",
    "South Korea": "South Korea",
    "Korea Republic": "South Korea",
    "Korea DPR": "North Korea",
    "IR Iran": "Iran",
    "Côte d'Ivoire": "Ivory Coast",
    "Cote d'Ivoire": "Ivory Coast",
    "Czechia": "Czech Republic",
    "Türkiye": "Turkey",
    "Turkiye": "Turkey",
    "Cabo Verde": "Cape Verde",
    "DR Congo": "DR Congo",
    "Congo DR": "DR Congo",
    "Bosnia": "Bosnia and Herzegovina",
}


def normalize_team(name: str) -> str:
    if not isinstance(name, str):
        return name
    name = name.strip()
    return _ALIASES.get(name, name)
