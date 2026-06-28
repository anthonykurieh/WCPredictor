"""Togglable data signals layered on top of the base prediction.

Each signal is independently switchable and contributes a per-side multiplier to
expected goals (or a 1X2 prior). Everything is transparent: `compute` returns a
breakdown row per signal so the UI can show exactly what each data point did.

Signals (xG multipliers):
  weather_heat   forecast temp/rain at the venue (roof-sheltered stadiums dampen)
  altitude       venue altitude fatigue for non-acclimatised teams (Azteca etc.)
  travel         distance from each team's previous match venue (fatigue)
  surface        pitch surface (temporary grass over turf plays slightly slower)
  recent_form    most-recent-K-match scoring vs baseline (time-bias / momentum)
  injuries       squad availability from the news layer (needs ANTHROPIC_API_KEY)

Prior (1X2 blend):
  market         Polymarket-implied probabilities, best-effort (no-op if absent)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..data import results, venues, weather as weather_mod
from .elo import _HOME_ADVANTAGE  # noqa: F401  (kept for reference)

_LEAGUE_AVG_GF = 1.35   # long-run goals per team per international match


@dataclass
class SignalConfig:
    weather_heat: bool = False
    altitude: bool = False
    travel: bool = False
    surface: bool = False
    recent_form: bool = False
    injuries: bool = False
    recency_strength: float = 0.5    # 0..1 weight on recent-form deviation
    recent_window: int = 5           # matches counted as "recent"
    kickoff_hour: int = 18           # local kickoff time (drives heat/humidity)


# --- helpers -------------------------------------------------------------
def _haversine(a: dict, b: dict) -> float:
    R = 6371.0
    p1, p2 = math.radians(a["lat"]), math.radians(b["lat"])
    dphi = math.radians(b["lat"] - a["lat"])
    dl = math.radians(b["lon"] - a["lon"])
    h = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(h))


def _prev_venue(team: str, date, fx) -> str | None:
    prior = fx[((fx.home_team == team) | (fx.away_team == team)) & (fx.date < date)]
    return prior.iloc[-1]["city"] if len(prior) else None


def _recent_goals(team: str, window: int) -> tuple[float, float] | None:
    df = results.played_matches()
    m = df[(df.home_team == team) | (df.away_team == team)].tail(window)
    if m.empty:
        return None
    gf = ga = 0
    for r in m.itertuples(index=False):
        if r.home_team == team:
            gf += r.home_score; ga += r.away_score
        else:
            gf += r.away_score; ga += r.home_score
    return gf / len(m), ga / len(m)


# --- individual signal multipliers --------------------------------------
def _weather_heat(city, country, date, sheltered, hour) -> tuple[float, str]:
    wx = weather_mod.forecast(city, country, str(date), hour=hour) if city else None
    if not wx:
        return 1.0, "no forecast"
    # Prefer apparent temperature at kickoff (folds in humidity + wind).
    feels = wx.get("apparent_temp_c")
    t = wx.get("temp_c", wx.get("temp_max_c"))
    humid = wx.get("humidity_pct")
    heat = feels if feels is not None else t
    mult = 1.0
    if heat is not None:
        if heat >= 34:
            mult *= 0.93
        elif heat >= 30:
            mult *= 0.96
        elif heat >= 27:
            mult *= 0.98
    # Oppressive humidity compounds heat fatigue.
    if humid is not None and humid >= 75 and (heat or 0) >= 27:
        mult *= 0.98
    # Rain thresholds are unit-specific: hourly is mm/hour, daily is mm/day total.
    rain_h, rain_d = wx.get("precip_mm_hour"), wx.get("precip_mm")
    if rain_h is not None and rain_h >= 2:        # ~2 mm/h = steady rain at kickoff
        mult *= 0.98
    elif rain_d is not None and rain_d >= 10:     # ~10 mm over the day = wet pitch
        mult *= 0.98
    if sheltered:                      # roof blunts heat/rain
        mult = 1 - (1 - mult) * 0.5
    note = f"{hour:02d}:00 · feels {heat:.0f}°C" if heat is not None else "n/a"
    if humid is not None:
        note += f", {humid:.0f}% RH"
    if sheltered:
        note += " (sheltered)"
    return mult, note


def _altitude(venue, team) -> tuple[float, str]:
    alt = venue["altitude"]
    if alt < 1200 or team in venues.ALTITUDE_ACCLIMATISED:
        return 1.0, f"{alt} m, no penalty"
    # graded fatigue penalty for non-acclimatised teams
    pen = 0.04 if alt >= 2000 else 0.02
    return 1 - pen, f"{alt} m, -{pen:.0%} (non-acclimatised)"


def _travel(team, fixture_city, date, fx) -> tuple[float, str]:
    prev = _prev_venue(team, date, fx)
    if not prev or prev == fixture_city:
        return 1.0, "no prior trip"
    va, vb = venues.get(prev), venues.get(fixture_city)
    if not (va and vb):
        return 1.0, "venue unknown"
    dist = _haversine(va, vb)
    if dist < 1500:
        return 1.0, f"{dist:.0f} km"
    pen = min(0.04, 0.02 * (dist / 2500))
    return 1 - pen, f"{dist:.0f} km from {prev}, -{pen:.1%}"


def _surface(venue) -> tuple[float, str]:
    s = venue["surface"]
    if s == "temporary":
        return 0.98, "temporary grass (slightly slower/unfamiliar)"
    return 1.0, f"{s} grass"


def _recent_form(team, cfg) -> tuple[float, str]:
    rg = _recent_goals(team, cfg.recent_window)
    if not rg:
        return 1.0, "no recent matches"
    gf, _ = rg
    ratio = gf / _LEAGUE_AVG_GF
    mult = float(np.clip(1 + cfg.recency_strength * (ratio - 1), 0.85, 1.18))
    return mult, f"{gf:.1f} GF/game last {cfg.recent_window} (×{mult:.2f})"


def _injuries(team) -> tuple[float, str]:
    from ..generative import news
    m = news.availability_multiplier(team)
    return m, ("full strength" if m >= 0.999 else f"depleted (×{m:.2f})")


# --- orchestration -------------------------------------------------------
def compute(home: str, away: str, fixture_row, cfg: SignalConfig):
    """Return (home_xg_mult, away_xg_mult, breakdown rows)."""
    city = fixture_row.get("city") if fixture_row is not None else None
    country = fixture_row.get("country") if fixture_row is not None else None
    date = fixture_row.get("date") if fixture_row is not None else None
    venue = venues.get(city) if city else None
    hm, am = 1.0, 1.0
    rows = []

    def add(sig, h, a, note):
        nonlocal hm, am
        hm *= h; am *= a
        rows.append({"signal": sig, "home_x": round(h, 3), "away_x": round(a, 3), "note": note})

    if cfg.weather_heat and venue is not None:
        m, note = _weather_heat(city, country, date.date() if date is not None else None,
                                venue["climate_sheltered"], cfg.kickoff_hour)
        add("Weather/heat/humidity", m, m, note)
    if cfg.altitude and venue is not None:
        mh, nh = _altitude(venue, home)
        ma, na = _altitude(venue, away)
        add("Altitude", mh, ma, f"H: {nh} | A: {na}")
    if cfg.travel and venue is not None and date is not None:
        from ..data import fixtures as fxmod
        fx = fxmod.world_cup_2026()
        mh, nh = _travel(home, city, date, fx)
        ma, na = _travel(away, city, date, fx)
        add("Travel", mh, ma, f"H: {nh} | A: {na}")
    if cfg.surface and venue is not None:
        m, note = _surface(venue)
        add("Pitch surface", m, m, note)
    if cfg.recent_form:
        mh, nh = _recent_form(home, cfg)
        ma, na = _recent_form(away, cfg)
        add("Recent form", mh, ma, f"H: {nh} | A: {na}")
    if cfg.injuries:
        mh, nh = _injuries(home)
        ma, na = _injuries(away)
        add("Injuries/availability", mh, ma, f"H: {nh} | A: {na}")

    return hm, am, rows


def predict_with_signals(predictor, home, away, fixture_row, cfg: SignalConfig):
    """Apply enabled signals to the base prediction; return (Prediction, breakdown).

    Note: the market is intentionally NOT blended here — market prices belong in
    the betting layer (de-vig + edge in `betting/`) and, as a model voter, in the
    ensemble. Keeping it out of the xG-multiplier path avoids double-counting.
    """
    hm, am, rows = compute(home, away, fixture_row, cfg)
    neutral = True
    if fixture_row is not None and "neutral" in fixture_row:
        neutral = bool(fixture_row["neutral"])
    pred = predictor.predict(home, away, neutral=neutral,
                             home_xg_mult=hm, away_xg_mult=am)
    return pred, rows
