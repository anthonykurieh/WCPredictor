"""FastAPI backend for WC Predictor.

A thin REST layer over the existing `wcpredictor` package. Every endpoint just
calls the same functions the Streamlit app used, so the model logic stays in one
place and the React front-end (hosted on Vercel) is a pure view layer.

Run locally:   uvicorn backend.main:app --reload --port 8000
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

# Make the project root importable when launched from anywhere.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from wcpredictor import config
from wcpredictor.betting import (bankroll, betlog, book, oddsapi,
                                 odds as oddsmath, scanner, value)
from wcpredictor.data import fixtures, venues
from wcpredictor.eval import observability as obs
from wcpredictor.features import elo as elo_mod
from wcpredictor.features import signals as sig
from wcpredictor.models import dixon_coles, explain
from wcpredictor.models.ensemble import VotingEnsemble
from wcpredictor.models.ml_models import MLModels
from wcpredictor.models.predict import Predictor

app = FastAPI(title="WC Predictor API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # tighten to your Vercel domain in prod if desired
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- lazily-cached singletons --------------------------------------------
_PRED: Predictor | None = None
_ENS: VotingEnsemble | None = None


def get_predictor() -> Predictor:
    global _PRED
    if _PRED is None:
        try:
            dc = dixon_coles.DixonColes.load()
        except FileNotFoundError:
            raise HTTPException(503, "No fitted model. Run `python -m wcpredictor.pipeline build`.")
        from wcpredictor.data import results
        _PRED = Predictor(dc, elo_mod.build(results.load()))
    return _PRED


def get_ensemble() -> VotingEnsemble | None:
    global _ENS
    if _ENS is None:
        try:
            ml = MLModels.load()
        except FileNotFoundError:
            return None
        weights = {n: 1.0 / max(m["train_log_loss"], 1e-3) for n, m in ml.train_metrics.items()}
        weights.update({"DixonColes": 1.0, "Elo": 1.0})
        tot = sum(weights.values())
        weights = {k: v / tot for k, v in weights.items()}
        _ENS = VotingEnsemble(get_predictor(), ml, weights=weights)
    return _ENS


def _df_records(df: pd.DataFrame) -> list[dict]:
    return df.replace({np.nan: None}).to_dict("records")


# --- request models ------------------------------------------------------
class SignalsIn(BaseModel):
    enabled: bool = False
    weather_heat: bool = False
    altitude: bool = True
    travel: bool = False
    surface: bool = True
    recent_form: bool = True
    injuries: bool = False
    recency_strength: float = 0.5
    recent_window: int = 5
    kickoff_hour: int = 18
    city: str | None = None
    date: str | None = None


class PredictIn(BaseModel):
    home: str
    away: str
    neutral: bool = True
    signals: SignalsIn | None = None


class EnsembleIn(BaseModel):
    home: str
    away: str
    neutral: bool = True
    method: str = "weighted"


class SimIn(BaseModel):
    iterations: int = 10000


class ValueIn(BaseModel):
    home: str
    away: str
    neutral: bool = True
    odds: dict          # {"Home":.., "Draw":.., "Away":..}
    kelly_frac: float = 0.25
    devig: str = "multiplicative"
    bankroll: float = 1000.0


class MarketsIn(BaseModel):
    home: str
    away: str
    neutral: bool = True


class ScanIn(BaseModel):
    events: list[dict]
    bankroll: float = 1000.0
    kelly_frac: float = 0.25
    min_edge: float = 0.02
    devig: str = "multiplicative"


class StakingIn(BaseModel):
    edge: float = 0.05
    odds: float = 2.4
    n_bets: int = 200
    kelly_frac: float = 0.25
    paths: int = 300


class PreviewIn(BaseModel):
    home: str
    away: str
    neutral: bool = True
    signals: SignalsIn | None = None


class BetLogAddIn(BaseModel):
    rows: list[dict]


class BetLogSaveIn(BaseModel):
    rows: list[dict]


# --- meta ----------------------------------------------------------------
@app.get("/api/health")
def health():
    ok = True
    try:
        get_predictor()
    except HTTPException:
        ok = False
    return {"ok": ok, "model_loaded": _PRED is not None,
            "llm": bool(config.ANTHROPIC_API_KEY), "odds_api": oddsapi.available()}


@app.get("/api/teams")
def teams():
    return {"teams": fixtures.teams()}


@app.get("/api/venues")
def venue_list():
    return {"venues": [{"city": c, **v} for c, v in venues.VENUES.items()]}


# --- prediction ----------------------------------------------------------
def _signal_compute(home, away, neutral, s: SignalsIn | None):
    """Return (home_mult, away_mult, rows, resolved_city)."""
    if not s or not s.enabled:
        return 1.0, 1.0, [], None
    fx = fixtures.world_cup_2026()
    match_row = fx[((fx.home_team == home) & (fx.away_team == away)) |
                   ((fx.home_team == away) & (fx.away_team == home))]
    city = s.city or (match_row.iloc[0]["city"] if len(match_row) else list(venues.VENUES)[0])
    date = pd.Timestamp(s.date) if s.date else (
        match_row.iloc[0]["date"] if len(match_row) else pd.Timestamp("2026-06-11"))
    country = (match_row.iloc[0]["country"] if len(match_row)
               else venues.VENUES.get(city, {}).get("country", "United States"))
    cfg = sig.SignalConfig(
        weather_heat=s.weather_heat, altitude=s.altitude, travel=s.travel,
        surface=s.surface, recent_form=s.recent_form, injuries=s.injuries,
        recency_strength=s.recency_strength, recent_window=s.recent_window,
        kickoff_hour=s.kickoff_hour)
    fixture_row = {"city": city, "country": country, "date": date, "neutral": neutral}
    hm, am, rows = sig.compute(home, away, fixture_row, cfg)
    return hm, am, rows, city


@app.post("/api/predict")
def predict(req: PredictIn):
    p = get_predictor()
    if req.home == req.away:
        raise HTTPException(400, "Pick two different teams.")
    if req.home not in p.dc.attack or req.away not in p.dc.attack:
        raise HTTPException(404, "Unknown team(s) for the fitted model.")

    hm, am, sig_rows, city = _signal_compute(req.home, req.away, req.neutral, req.signals)
    base = p.predict(req.home, req.away, neutral=req.neutral)
    pred = p.predict(req.home, req.away, neutral=req.neutral,
                     home_xg_mult=hm, away_xg_mult=am)
    s = pred.summary()
    dec = explain.decompose(p, req.home, req.away, neutral=req.neutral,
                            home_xg_mult=hm, away_xg_mult=am)
    sens = explain.sensitivity(p, req.home, req.away, req.neutral)

    return {
        "home": req.home, "away": req.away, "neutral": req.neutral,
        "summary": s,
        "blended_1x2": list(pred.blended_1x2),
        "base_1x2": list(base.blended_1x2),
        "elo_1x2": list(pred.elo_1x2),
        "matrix": np.round(pred.markets.matrix, 6).tolist(),
        "over_under": pred.markets.over_under,
        "btts_yes": pred.markets.btts_yes,
        "signals": {"home_mult": round(hm, 4), "away_mult": round(am, 4),
                    "rows": sig_rows, "city": city},
        "explain": dec,
        "sensitivity": sens,
    }


@app.post("/api/ensemble")
def ensemble(req: EnsembleIn):
    ens = get_ensemble()
    if ens is None:
        raise HTTPException(503, "ML models not trained. Run `pipeline build`.")
    return ens.vote(req.home, req.away, neutral=req.neutral, method=req.method)


# --- fixtures ------------------------------------------------------------
@app.get("/api/fixtures")
def fixtures_endpoint(upcoming: bool = False, predictions: bool = False,
                      limit: int = Query(200, ge=1, le=500)):
    fx = fixtures.upcoming(limit) if upcoming else fixtures.world_cup_2026().head(limit)
    rows = []
    p = get_predictor() if predictions else None
    for r in fx.itertuples(index=False):
        row = {"date": str(r.date.date()), "home_team": r.home_team,
               "away_team": r.away_team, "city": r.city, "country": r.country,
               "neutral": bool(r.neutral), "played": bool(r.played),
               "home_score": None if pd.isna(r.home_score) else int(r.home_score),
               "away_score": None if pd.isna(r.away_score) else int(r.away_score)}
        if p is not None:
            pr = p.predict(r.home_team, r.away_team, neutral=bool(r.neutral))
            hh, dd, aa = pr.blended_1x2
            row.update(p_home=hh, p_draw=dd, p_away=aa,
                       score=pr.markets.top_scores[0][0])
        rows.append(row)
    return {"fixtures": rows}


# --- tournament sim ------------------------------------------------------
@app.post("/api/sim")
def sim(req: SimIn):
    from wcpredictor.sim.tournament import TournamentSimulator
    iters = max(1000, min(req.iterations, 50000))
    res = TournamentSimulator(get_predictor()).run(iterations=iters)
    summ = obs.sim_summary(res)
    conv = obs.sim_convergence(res, iters)
    return {"iterations": iters, "rows": _df_records(res),
            "summary": summ, "convergence": _df_records(conv)}


@app.post("/api/ablation")
def ablation(req: SimIn):
    iters = max(1000, min(req.iterations, 10000))
    abl = obs.sim_ablation(get_predictor(), iterations=iters)
    return {"rows": _df_records(abl), "columns": list(abl.columns)}


# --- ratings -------------------------------------------------------------
@app.get("/api/ratings")
def ratings():
    p = get_predictor()
    elo_df = elo_mod.ratings_frame(p.elo)
    team_set = set(fixtures.teams())
    elo_df = elo_df[elo_df["team"].isin(team_set)].reset_index(drop=True)
    atk = pd.DataFrame({"team": list(p.dc.attack),
                        "attack": list(p.dc.attack.values()),
                        "defence": [p.dc.defence[t] for t in p.dc.attack]})
    merged = elo_df.merge(atk, on="team", how="left").dropna(subset=["attack"])
    merged = merged.sort_values("elo", ascending=False).reset_index(drop=True)
    return {"rows": _df_records(merged)}


# --- observability -------------------------------------------------------
@app.get("/api/observability")
def observability():
    return {"data": obs.data_metrics(), "model": obs.model_metrics(),
            "prediction_health": _df_records(obs.prediction_health(get_predictor()))}


@app.post("/api/backtest")
def backtest(cutoff: str = "2022-06-01"):
    from wcpredictor.eval import backtest as bt
    return bt.run(cutoff=cutoff)


@app.post("/api/leaderboard")
def leaderboard(cutoff: str = "2022-06-01"):
    from wcpredictor.eval import model_compare
    lb = model_compare.run(cutoff=cutoff)
    fi = []
    ens = get_ensemble()
    if ens is not None and ens.ml is not None:
        from wcpredictor.models.ml_models import feature_importance
        fidf = feature_importance(ens.ml)
        if not fidf.empty:
            fi = _df_records(fidf)
    return {"leaderboard": lb["leaderboard"], "weights": lb.get("weights", {}),
            "feature_importance": fi}


# --- betting -------------------------------------------------------------
@app.post("/api/betting/value")
def betting_value(req: ValueIn):
    p = get_predictor()
    bp = p.predict(req.home, req.away, neutral=req.neutral)
    r = book.result_1x2(bp.markets.matrix)
    model = {req.home: r["Home"], "Draw": r["Draw"], req.away: r["Away"]}
    keymap = {req.home: "Home", "Draw": "Draw", req.away: "Away"}
    book_odds = {k: float(v) for k, v in req.odds.items() if v and float(v) > 1.0}
    if len(book_odds) < 2:
        raise HTTPException(400, "Provide at least two valid decimal odds (>1.0).")
    over = oddsmath.overround(list(book_odds.values()))
    fair_probs = oddsmath.remove_vig(list(book_odds.values()), method=req.devig)
    fair_map = dict(zip(book_odds, fair_probs))
    rows = []
    for sel in book_odds:
        vb = value.evaluate(sel, model[sel], book_odds[sel], fair_map[sel], req.kelly_frac)
        rows.append({"selection": sel, "model_prob": vb.model_prob,
                     "fair_market_prob": vb.fair_market_prob, "book_odds": vb.book_odds,
                     "model_fair_odds": round(oddsmath.fair_odds(vb.model_prob), 3),
                     "edge": vb.edge, "kelly_stake": vb.kelly * req.bankroll,
                     "kelly_pct": vb.kelly, "value": vb.edge > 0})
    best = max(rows, key=lambda x: x["edge"])
    return {"overround": over, "devig": req.devig, "rows": rows, "best": best,
            "fair_probs": fair_map, "default_fair_odds":
                {req.home: round(oddsmath.fair_odds(r["Home"]) * 1.05, 2),
                 "Draw": round(oddsmath.fair_odds(r["Draw"]) * 1.05, 2),
                 req.away: round(oddsmath.fair_odds(r["Away"]) * 1.05, 2)}}


@app.post("/api/betting/markets")
def betting_markets(req: MarketsIn):
    p = get_predictor()
    bp = p.predict(req.home, req.away, neutral=req.neutral)
    return {"markets": book.all_markets(bp.markets.matrix, req.home, req.away)}


@app.get("/api/betting/oddscard")
def betting_oddscard():
    p = get_predictor()
    rows = []
    for r in fixtures.upcoming().itertuples(index=False):
        pp = p.predict(r.home_team, r.away_team, neutral=bool(r.neutral))
        res = book.result_1x2(pp.markets.matrix)
        o25 = sum(c for (i, j), c in np.ndenumerate(pp.markets.matrix) if i + j > 2)
        rows.append({"date": str(r.date.date()), "home": r.home_team, "away": r.away_team,
                     "home_odds": round(oddsmath.fair_odds(res["Home"]), 2),
                     "draw_odds": round(oddsmath.fair_odds(res["Draw"]), 2),
                     "away_odds": round(oddsmath.fair_odds(res["Away"]), 2),
                     "o25_odds": round(oddsmath.fair_odds(o25), 2)})
    return {"rows": rows, "odds_api": oddsapi.available()}


@app.post("/api/betting/scan")
def betting_scan(req: ScanIn):
    recs = scanner.scan_1x2(get_predictor(), req.events, bankroll=req.bankroll,
                            kelly_frac=req.kelly_frac, min_edge=req.min_edge,
                            devig=req.devig)
    return {"recs": _df_records(recs) if len(recs) else []}


@app.get("/api/betting/scan-live")
def betting_scan_live(bankroll: float = 1000.0, kelly_frac: float = 0.25,
                      min_edge: float = 0.02, devig: str = "multiplicative"):
    if not oddsapi.available():
        raise HTTPException(503, "Set ODDS_API_KEY to fetch live odds.")
    events = scanner.events_from_live()
    recs = scanner.scan_1x2(get_predictor(), events, bankroll=bankroll,
                            kelly_frac=kelly_frac, min_edge=min_edge, devig=devig)
    return {"events": len(events), "recs": _df_records(recs) if len(recs) else []}


@app.post("/api/betting/staking-sim")
def staking_sim(req: StakingIn):
    true_p = (1 + req.edge) / req.odds
    rng = np.random.default_rng(0)
    flat_finals, kelly_finals, kcurve = [], [], None
    for path in range(req.paths):
        won = rng.random(req.n_bets) < true_p
        dfb = pd.DataFrame({"odds": req.odds, "model_prob": true_p, "won": won})
        f = bankroll.settle(dfb, staking="flat", flat_stake=10.0)
        k = bankroll.settle(dfb, staking="kelly", kelly_frac=req.kelly_frac)
        flat_finals.append(f["final_bankroll"])
        kelly_finals.append(k["final_bankroll"])
        if path == 0:
            kcurve = k["curve"]
    return {
        "flat_median": float(np.median(flat_finals)),
        "flat_bust_risk": float(np.mean(np.array(flat_finals) < 20)),
        "kelly_median": float(np.median(kelly_finals)),
        "kelly_bust_risk": float(np.mean(np.array(kelly_finals) < 20)),
        "sample_curve": kcurve,
    }


# --- bet log -------------------------------------------------------------
@app.get("/api/betting/log")
def betlog_get():
    return {"rows": _df_records(betlog.load()), "performance": betlog.performance()}


@app.post("/api/betting/log")
def betlog_add(req: BetLogAddIn):
    betlog.add(req.rows)
    return {"rows": _df_records(betlog.load()), "performance": betlog.performance()}


@app.put("/api/betting/log")
def betlog_save(req: BetLogSaveIn):
    betlog.save(pd.DataFrame(req.rows))
    return {"rows": _df_records(betlog.load()), "performance": betlog.performance()}


# --- odds converter (pure math) -----------------------------------------
@app.get("/api/betting/convert")
def convert(value: float, fmt: str = "decimal", num: float = 1.0, den: float = 1.0):
    if fmt == "decimal":
        dec = value
    elif fmt == "american":
        dec = oddsmath.american_to_decimal(value)
    elif fmt == "fractional":
        dec = oddsmath.fractional_to_decimal(num, den)
    elif fmt == "probability":
        dec = oddsmath.prob_to_decimal(value / 100)
    else:
        raise HTTPException(400, "Unknown format.")
    return {"decimal": dec, "american": oddsmath.decimal_to_american(dec),
            "prob": oddsmath.decimal_to_prob(dec)}


# --- AI preview ----------------------------------------------------------
@app.post("/api/preview")
def preview(req: PreviewIn):
    from wcpredictor.generative import llm, previews
    if not llm.available():
        raise HTTPException(503, "Set ANTHROPIC_API_KEY on the backend to enable AI previews.")
    p = get_predictor()
    hm, am, _, _ = _signal_compute(req.home, req.away, req.neutral, req.signals)
    pred = p.predict(req.home, req.away, neutral=req.neutral,
                     home_xg_mult=hm, away_xg_mult=am)
    text = previews.match_preview(pred)
    return {"text": text or "Preview unavailable."}


# --- advanced (StatsBomb) ------------------------------------------------
def _adv_guard():
    """The StatsBomb tables are big and optional; fail cleanly if not built."""
    from wcpredictor.data import statsbomb
    return statsbomb


@app.get("/api/advanced/available")
def advanced_available(year: int = 2022):
    from wcpredictor.features import advanced
    try:
        cache = _adv_guard()._DIR / f"team_table_{year}.parquet"
        return {"available": cache.exists(), "year": year}
    except Exception:
        return {"available": False, "year": year}


@app.get("/api/advanced/teams")
def advanced_teams(year: int = 2022):
    from wcpredictor.features import advanced
    try:
        return {"rows": _df_records(advanced.tournament_team_table(year))}
    except Exception as e:
        raise HTTPException(503, f"Advanced tables not built for {year}: {e}")


@app.get("/api/advanced/players")
def advanced_players(year: int = 2022):
    from wcpredictor.features import advanced
    try:
        return {"rows": _df_records(advanced.player_table(year))}
    except Exception as e:
        raise HTTPException(503, f"Advanced tables not built for {year}: {e}")


@app.get("/api/advanced/matches")
def advanced_matches(year: int = 2022):
    from wcpredictor.data import statsbomb
    try:
        mt = statsbomb.matches(year)
        return {"rows": _df_records(mt)}
    except Exception as e:
        raise HTTPException(503, f"StatsBomb matches unavailable for {year}: {e}")


@app.get("/api/advanced/match/{match_id}/metrics")
def advanced_match_metrics(match_id: int):
    from wcpredictor.features import advanced
    try:
        return {"metrics": advanced.team_match_metrics(match_id)}
    except Exception as e:
        raise HTTPException(503, f"Event data unavailable: {e}")


def _png(fig) -> Response:
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return Response(content=buf.getvalue(), media_type="image/png")


@app.get("/api/advanced/match/{match_id}/shotmap.png")
def advanced_shotmap(match_id: int, team: str):
    from wcpredictor.viz import pitch as viz
    try:
        return _png(viz.shot_map(match_id, team))
    except Exception as e:
        raise HTTPException(503, f"Cannot render shot map: {e}")


@app.get("/api/advanced/match/{match_id}/passnetwork.png")
def advanced_passnetwork(match_id: int, team: str):
    from wcpredictor.viz import pitch as viz
    try:
        return _png(viz.pass_network(match_id, team))
    except Exception as e:
        raise HTTPException(503, f"Cannot render pass network: {e}")


@app.get("/api/advanced/team/pizza.png")
def advanced_team_pizza(team: str, year: int = 2022):
    from wcpredictor.features import advanced
    from wcpredictor.viz import pitch as viz
    try:
        fig = viz.team_pizza(advanced.tournament_team_table(year), team)
        if fig is None:
            raise HTTPException(404, "Team not found.")
        return _png(fig)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(503, f"Cannot render team pizza: {e}")


@app.get("/api/advanced/scatter.png")
def advanced_scatter(year: int = 2022):
    from wcpredictor.features import advanced
    from wcpredictor.viz import pitch as viz
    try:
        return _png(viz.scatter_xg(advanced.tournament_team_table(year)))
    except Exception as e:
        raise HTTPException(503, f"Cannot render scatter: {e}")


@app.get("/api/advanced/player/pizza.png")
def advanced_player_pizza(player: str, year: int = 2022):
    from wcpredictor.features import advanced
    from wcpredictor.viz import pitch as viz
    try:
        fig = viz.player_pizza(advanced.player_table(year), player)
        if fig is None:
            raise HTTPException(404, "Player not found.")
        return _png(fig)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(503, f"Cannot render player pizza: {e}")


@app.get("/api/advanced/player/heatmap.png")
def advanced_player_heatmap(player: str, year: int = 2022, match_id: int | None = None):
    from wcpredictor.features import advanced
    from wcpredictor.viz import pitch as viz
    try:
        if match_id:
            locs = advanced.located_events(match_id, player)
        else:
            locs = advanced.player_locations(player, year)
        return _png(viz.player_heatmap(locs, player.split()[-1]))
    except Exception as e:
        raise HTTPException(503, f"Cannot render heatmap: {e}")
