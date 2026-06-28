"""Open-Meteo — free, keyless venue weather forecast.

Heat and rain measurably affect scoring (high heat -> fewer goals, slower
tempo). We geocode the fixture's city and read the forecast for match day,
exposing a small set of features the prediction layer can use to nudge xG.
"""
from __future__ import annotations

import time

import requests

from .. import config

_GEO_CACHE: dict[str, tuple[float, float] | None] = {}
_FC_CACHE: dict[str, dict] = {}


def geocode(city: str, country: str | None = None) -> tuple[float, float] | None:
    key = f"{city},{country}"
    if key in _GEO_CACHE:
        return _GEO_CACHE[key]
    try:
        data = requests.get(
            config.OPENMETEO_GEOCODE,
            params={"name": city, "count": 5, "language": "en"},
            timeout=15,
        ).json()
    except requests.RequestException:
        _GEO_CACHE[key] = None
        return None
    results = data.get("results") or []
    chosen = None
    for r in results:
        # Exact country match (substring matching can pick the wrong country).
        if country and country.strip().lower() != (r.get("country", "").strip().lower()):
            continue
        chosen = (r["latitude"], r["longitude"])
        break
    if chosen is None and results:
        chosen = (results[0]["latitude"], results[0]["longitude"])
    _GEO_CACHE[key] = chosen
    return chosen


def forecast(city: str, country: str, date: str, hour: int | None = None) -> dict | None:
    """Forecast for the venue on `date` (YYYY-MM-DD), optionally at kickoff `hour`.

    Returns daily aggregates plus, when `hour` is given, the conditions at that
    local hour: temperature, relative humidity, and apparent temperature (a
    heat-index that folds in humidity + wind — the number that actually drives
    player fatigue). None if unavailable (Open-Meteo forecasts ~16 days ahead).
    """
    key = f"{city},{country},{date},{hour}"
    if key in _FC_CACHE:
        return _FC_CACHE[key]
    coords = geocode(city, country)
    if coords is None:
        return None
    lat, lon = coords
    try:
        data = requests.get(
            config.OPENMETEO_FORECAST,
            params={
                "latitude": lat, "longitude": lon,
                "daily": "temperature_2m_max,temperature_2m_min,"
                         "precipitation_sum,wind_speed_10m_max",
                "hourly": "temperature_2m,relative_humidity_2m,"
                          "apparent_temperature,precipitation",
                "start_date": date, "end_date": date, "timezone": "auto",
            },
            timeout=15,
        ).json()
    except requests.RequestException:
        return None
    daily = data.get("daily") or {}
    _daily_keys = ("temperature_2m_max", "temperature_2m_min",
                   "precipitation_sum", "wind_speed_10m_max")
    # Require every field present and non-empty before indexing (guards against
    # a partial/malformed Open-Meteo response).
    if not daily.get("time") or not all(daily.get(k) for k in _daily_keys):
        _FC_CACHE[key] = None
        return None
    out = {
        "temp_max_c": daily["temperature_2m_max"][0],
        "temp_min_c": daily["temperature_2m_min"][0],
        "precip_mm": daily["precipitation_sum"][0],
        "wind_max_kmh": daily["wind_speed_10m_max"][0],
    }
    hourly = data.get("hourly") or {}
    _hourly_keys = ("temperature_2m", "relative_humidity_2m",
                    "apparent_temperature", "precipitation")
    if hour is not None and hourly.get("time") and all(hourly.get(k) for k in _hourly_keys):
        idx = min(max(hour, 0), len(hourly["time"]) - 1)
        out.update({
            "kickoff_hour": hour,
            "temp_c": hourly["temperature_2m"][idx],
            "humidity_pct": hourly["relative_humidity_2m"][idx],
            "apparent_temp_c": hourly["apparent_temperature"][idx],
            "precip_mm_hour": hourly["precipitation"][idx],
        })
    _FC_CACHE[key] = out
    return out
