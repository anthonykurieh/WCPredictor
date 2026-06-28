"""Central configuration. All paths and tunable constants live here."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# --- Paths ---------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache"
CACHE.mkdir(exist_ok=True)
MODEL_CACHE = CACHE / "models"
MODEL_CACHE.mkdir(exist_ok=True)

# --- Free data sources (no API key required) -----------------------------
# martj42/international_results: every international match since 1872, plus the
# already-scheduled WC2026 fixtures with venue city/country and neutral flag.
RESULTS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
GOALSCORERS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/goalscorers.csv"
SHOOTOUTS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/shootouts.csv"

# Open-Meteo: free, keyless weather forecast + geocoding.
OPENMETEO_GEOCODE = "https://geocoding-api.open-meteo.com/v1/search"
OPENMETEO_FORECAST = "https://api.open-meteo.com/v1/forecast"

# Polymarket Gamma API: free, keyless market-implied probabilities.
POLYMARKET_GAMMA = "https://gamma-api.polymarket.com"

# --- Optional keys (graceful degradation if absent) ----------------------
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
# The Odds API has a free tier (500 req/mo). Optional; market layer works
# off Polymarket without it.
ODDS_API_KEY = os.getenv("ODDS_API_KEY")

# Generative model used for previews + news extraction.
LLM_MODEL = os.getenv("WC_LLM_MODEL", "claude-opus-4-8")

# --- Modelling constants -------------------------------------------------
# Dixon-Coles time-decay: weight of a match halves every HALF_LIFE_DAYS.
HALF_LIFE_DAYS = 365 * 2.0
# Only fit on matches within this window (older data is downweighted to ~0).
TRAIN_WINDOW_YEARS = 12
# Max goals to enumerate in the scoreline distribution.
MAX_GOALS = 10
# Cap how strongly friendlies count vs competitive matches.
COMPETITION_WEIGHTS = {
    "FIFA World Cup": 1.0,
    "FIFA World Cup qualification": 0.9,
    "UEFA Euro": 1.0,
    "UEFA Euro qualification": 0.85,
    "Copa América": 1.0,
    "African Cup of Nations": 0.95,
    "AFC Asian Cup": 0.9,
    "UEFA Nations League": 0.9,
    "CONCACAF Gold Cup": 0.85,
    "Confederations Cup": 0.9,
    "Friendly": 0.5,
}
DEFAULT_COMPETITION_WEIGHT = 0.7

# Monte-Carlo tournament sim iterations.
SIM_ITERATIONS = 20_000
