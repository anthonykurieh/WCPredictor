"""Polymarket (Gamma API) — free, keyless market-implied probabilities.

We pull World-Cup-related markets and expose normalised outcome probabilities.
Market prices are the single strongest public predictor we have, so they enter
the ensemble as a heavily-weighted prior. Degrades gracefully (returns empty)
if the API is unreachable.
"""
from __future__ import annotations

import time

import requests

from .. import config
from .results import normalize_team

_CACHE: dict[str, tuple[float, list]] = {}
_TTL = 900  # 15 min


def _get(path: str, params: dict) -> list | dict:
    url = f"{config.POLYMARKET_GAMMA}{path}"
    resp = requests.get(url, params=params, timeout=20)
    resp.raise_for_status()
    return resp.json()


def search_markets(query: str = "World Cup", limit: int = 200) -> list[dict]:
    """Return active markets whose question matches the query."""
    key = f"{query}:{limit}"
    if key in _CACHE and time.time() - _CACHE[key][0] < _TTL:
        return _CACHE[key][1]
    try:
        data = _get("/markets", {"closed": "false", "limit": limit, "search": query})
    except requests.RequestException:
        return _CACHE.get(key, (0, []))[1]
    markets = data if isinstance(data, list) else data.get("data", [])
    _CACHE[key] = (time.time(), markets)
    return markets


def winner_probabilities() -> dict[str, float]:
    """Best-effort: tournament-winner implied probability per team.

    Looks for a 'Winner' style market and reads outcome prices. Returns
    {team: implied_prob}. Empty dict if nothing usable is found.
    """
    out: dict[str, float] = {}
    for m in search_markets("World Cup 2026 winner"):
        question = (m.get("question") or "").lower()
        if "win" not in question:
            continue
        outcomes = m.get("outcomes") or m.get("tokens") or []
        prices = m.get("outcomePrices") or []
        # Gamma encodes outcomes/prices as parallel lists or token dicts.
        if isinstance(outcomes, list) and prices and len(outcomes) == len(prices):
            for name, price in zip(outcomes, prices):
                try:
                    out[normalize_team(str(name))] = float(price)
                except (TypeError, ValueError):
                    continue
    # Normalise so the field sums to 1 (removes the book's overround).
    total = sum(out.values())
    if total > 0:
        out = {k: v / total for k, v in out.items()}
    return out
