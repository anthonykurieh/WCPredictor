"""The Odds API connector — live bookmaker odds (optional, free tier).

Needs a free API key in ODDS_API_KEY (500 requests/month). Without it, the
betting tab falls back to manual odds entry. Returns per-match 1X2 (and totals)
across many books so the model can be compared to the real market and the best
available price found.
"""
from __future__ import annotations

import time

import requests

from .. import config

_BASE = "https://api.the-odds-api.com/v4"
_CACHE: dict[str, tuple[float, list]] = {}
_TTL = 600


def available() -> bool:
    return bool(config.ODDS_API_KEY)


def list_soccer_sports() -> list[dict]:
    if not available():
        return []
    try:
        r = requests.get(f"{_BASE}/sports", params={"apiKey": config.ODDS_API_KEY}, timeout=20)
        r.raise_for_status()
        return [s for s in r.json() if s.get("group") == "Soccer" and s.get("active")]
    except requests.RequestException:
        return []


def odds(sport_key: str = "soccer_fifa_world_cup", regions: str = "us,uk,eu",
         markets: str = "h2h,totals") -> list[dict]:
    """Raw odds payload for a sport. Cached. Empty list on any failure."""
    if not available():
        return []
    key = f"{sport_key}:{regions}:{markets}"
    if key in _CACHE and time.time() - _CACHE[key][0] < _TTL:
        return _CACHE[key][1]
    try:
        r = requests.get(f"{_BASE}/sports/{sport_key}/odds",
                         params={"apiKey": config.ODDS_API_KEY, "regions": regions,
                                 "markets": markets, "oddsFormat": "decimal"}, timeout=25)
        r.raise_for_status()
        data = r.json()
    except requests.RequestException:
        return _CACHE.get(key, (0, []))[1]
    _CACHE[key] = (time.time(), data)
    return data


def best_h2h(event: dict) -> dict:
    """Best (highest) available decimal price per outcome across all books."""
    best: dict[str, float] = {}
    for bk in event.get("bookmakers", []):
        for mk in bk.get("markets", []):
            if mk["key"] != "h2h":
                continue
            for o in mk["outcomes"]:
                name = o["name"]
                if name == event.get("home_team"):
                    name = "Home"
                elif name == event.get("away_team"):
                    name = "Away"
                elif name == "Draw":
                    name = "Draw"
                best[name] = max(best.get(name, 0), o["price"])
    return best
