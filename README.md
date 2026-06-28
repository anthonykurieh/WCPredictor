# ⚽ World Cup 2026 Predictor

A probabilistic predictor for the 2026 FIFA World Cup. It predicts **full
scorelines** (not just win/draw/loss) for every match, simulates the whole
tournament thousands of times, and wraps it all in a Streamlit dashboard with
AI-generated, web-grounded match previews.

It is honest about its ceiling: soccer is high-variance and the betting market
is extremely hard to beat. The design treats the market as a strong prior, not
a competitor, and reports calibrated probabilities with backtested metrics.

## What's inside

| Layer | What it does |
|---|---|
| **Data** (`data/`) | All free, keyless sources. 150 years of international results + the WC2026 schedule with venues ([martj42/international_results](https://github.com/martj42/international_results)); [Open-Meteo](https://open-meteo.com) venue weather; [Polymarket](https://polymarket.com) market-implied probabilities. |
| **Features** (`features/`) | International **Elo** ratings computed from match history (strength prior, great for sparse-history nations). |
| **Model** (`models/`) | **Dixon–Coles** bivariate-Poisson goals model (Dixon & Coles, 1997) with time-decay + competition weighting → a full scoreline distribution → every market (1X2, exact score, over/under, BTTS), blended with Elo. |
| **Simulator** (`sim/`) | Monte-Carlo of the 48-team / 12-group format → each team's probability of reaching each round and winning the cup. |
| **Generative** (`generative/`) | Statistical score sampling **is** the generative model. On top: LLM **match previews**, **news/injury ingestion** (→ availability features), and **manager tactical profiles + backgrounds and player histories** — all web-grounded via the Anthropic API. |
| **Advanced metrics** (`features/advanced.py`, `viz/`) | StatsBomb open event data (free, keyless) for WC 2018 & 2022 → **xG, npxG, PPDA (pressing), field tilt, progressive passes, possession, pressures**, plus shot maps, pass networks, team style pizzas, and player percentile radars (mplsoccer). |
| **ML + voting** (`models/ml_models.py`, `models/ensemble.py`) | Gradient Boosting, Random Forest, Logistic Regression on causal features, combined with Dixon-Coles + Elo via soft/weighted **voting** — the ensemble beats every single model on holdout. |
| **Eval** (`eval/`) | Holdout backtest + multi-model leaderboard: log-loss, Brier, accuracy, calibration vs. baseline. |
| **App** (`app/`) | Streamlit dashboard: match predictor with a scoreline heatmap, fixtures, tournament sim, ratings. |

### The literature it's built on
Dixon & Coles (1997) *Modelling Association Football Scores and Inefficiencies
in the Football Betting Market*; Maher (1982); Karlis & Ntzoufras (2003);
Baio & Blangiardo (2010); World Football Elo.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Download data + fit and cache the models (~15s)
python -m wcpredictor.pipeline build

# 2. (optional) sanity-check the model against history
python -m wcpredictor.pipeline backtest 2022-01-01

# 3. Simulate the tournament
python -m wcpredictor.pipeline sim 20000

# 4. Compare all models (Dixon-Coles, Elo, GBM, RF, LogReg + voting ensembles)
python -m wcpredictor.pipeline compare 2022-06-01

# 5. Precompute advanced StatsBomb metrics (xG, PPDA, …) for a World Cup
python -m wcpredictor.pipeline advanced 2022

# 6. Launch the dashboard
streamlit run wcpredictor/app/streamlit_app.py
```

One-off prediction from the CLI:

```bash
python -m wcpredictor.pipeline predict Brazil Argentina
```

## Web app (Next.js + FastAPI, deployable to Vercel)

Alongside the Streamlit dashboard, the same model powers a split web stack you
can host publicly:

- `backend/` — a **FastAPI** layer over `wcpredictor` (same predictions, sim,
  betting, ratings, observability, StatsBomb viz). Runs on Render.
- `frontend/` — a **Next.js** UI mirroring all seven tabs. Runs on Vercel.

```bash
# backend
pip install -r backend/requirements.txt
uvicorn backend.main:app --reload --port 8000
# frontend
cd frontend && npm install && npm run dev
```

Full hosting walkthrough (Vercel + Render): see [DEPLOY.md](DEPLOY.md).

## Generative features (optional)

The statistical core needs **no API keys**. To enable AI previews, news/injury
ingestion, and manager/player context, copy `.env.example` to `.env` and set
`ANTHROPIC_API_KEY`. These use `claude-opus-4-8` with the web-search tool and
cache results to `cache/` so you don't re-pay per team.

## Reliability notes
- **Backtest before trusting it.** `pipeline backtest <cutoff>` fits only on
  pre-cutoff data and scores the following window — no leakage. The model
  should beat the base-rate baseline on log-loss and Brier.
- **Calibration matters more than accuracy.** Check the reliability table in the
  backtest output: predicted vs. actual win rates per confidence bin.
- **The knockout bracket uses snake-seeding** by simulated group strength — a
  documented approximation of FIFA's official R32 mapping. Good enough for
  advancement probabilities; not the literal official bracket.

## Project layout
```
wcpredictor/
  config.py          paths, sources, model constants
  data/              results, fixtures, weather, polymarket
  features/elo.py    international Elo
  models/            dixon_coles, markets, predict
  sim/tournament.py  Monte-Carlo simulator
  generative/        llm, previews, news, context (managers/players)
  eval/backtest.py   holdout metrics
  app/               Streamlit dashboard
  pipeline.py        build / sim / backtest / predict CLI
```
