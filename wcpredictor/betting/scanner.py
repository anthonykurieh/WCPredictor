"""Automated value scanner — 'which bets should I place?'

Takes a set of matches with bookmaker odds (from the live feed or entered in a
batch), prices each with the model, de-vigs the book, and returns every
positive-edge selection ranked by edge, with a Kelly stake. This is the
decision surface: a ranked card of candidate value bets.

Important honesty: a positive edge here means the *model disagrees with the
book*. Whether that disagreement is real profit depends on whether the model is
sharper than the market — which is only proven by beating the closing line over
time. Treat these as hypotheses to track, not guaranteed winners.
"""
from __future__ import annotations

import pandas as pd

from ..data.results import normalize_team
from . import book, odds as om, oddsapi, value


def _eligible(predictor, home, away) -> bool:
    return home in predictor.dc.attack and away in predictor.dc.attack


def scan_1x2(predictor, events: list[dict], bankroll: float = 1000.0,
             kelly_frac: float = 0.25, min_edge: float = 0.02,
             devig: str = "multiplicative") -> pd.DataFrame:
    """events: [{home, away, neutral, odds:{Home,Draw,Away}}]. Returns ranked recs."""
    recs = []
    for e in events:
        home, away = normalize_team(e["home"]), normalize_team(e["away"])
        if not _eligible(predictor, home, away):
            continue
        bo = {k: v for k, v in e.get("odds", {}).items() if v and v > 1.0}
        if len(bo) < 2:
            continue
        p = predictor.predict(home, away, neutral=e.get("neutral", True))
        r = book.result_1x2(p.markets.matrix)
        model = {"Home": r["Home"], "Draw": r["Draw"], "Away": r["Away"]}
        label = {"Home": home, "Draw": "Draw", "Away": away}
        keys = [k for k in ("Home", "Draw", "Away") if k in bo]
        fair = dict(zip(keys, om.remove_vig([bo[k] for k in keys], method=devig)))
        for k in keys:
            vb = value.evaluate(label[k], model[k], bo[k], fair[k], kelly_frac)
            if vb.edge > min_edge:
                recs.append({
                    "match": f"{home} v {away}", "market": "1X2", "selection": vb.selection,
                    "odds": round(vb.book_odds, 2), "model_prob": round(vb.model_prob, 3),
                    "fair_mkt_prob": round(vb.fair_market_prob, 3),
                    "edge": round(vb.edge, 4), "kelly_pct": round(vb.kelly, 4),
                    "stake": round(vb.kelly * bankroll, 2),
                })
    df = pd.DataFrame(recs)
    return df.sort_values("edge", ascending=False).reset_index(drop=True) if len(df) else df


def scan_totals(predictor, events: list[dict], bankroll: float = 1000.0,
                kelly_frac: float = 0.25, min_edge: float = 0.02,
                devig: str = "multiplicative") -> pd.DataFrame:
    """events: [{home, away, neutral, totals:[{line, over, under}]}]."""
    recs = []
    for e in events:
        home, away = normalize_team(e["home"]), normalize_team(e["away"])
        if not _eligible(predictor, home, away):
            continue
        p = predictor.predict(home, away, neutral=e.get("neutral", True))
        ou = book.over_under(p.markets.matrix, lines=tuple(t["line"] for t in e.get("totals", [])))
        for t in e.get("totals", []):
            L = t["line"]
            over_p, under_p = t.get("over"), t.get("under")
            # Need BOTH sides to de-vig a totals market; skip if either is missing
            # (a fake placeholder odd would corrupt the fair price).
            if not over_p or not under_p or over_p <= 1.0 or under_p <= 1.0:
                continue
            pair = om.remove_vig([over_p, under_p], method=devig)
            for side, price in (("Over", over_p), ("Under", under_p)):
                mp = ou[f"{side} {L}"]
                fair = pair[0] if side == "Over" else pair[1]
                vb = value.evaluate(f"{side} {L}", mp, price, fair, kelly_frac)
                if vb.edge > min_edge:
                    recs.append({"match": f"{home} v {away}", "market": "Totals",
                                 "selection": f"{side} {L}", "odds": round(price, 2),
                                 "model_prob": round(mp, 3), "fair_mkt_prob": round(fair, 3),
                                 "edge": round(vb.edge, 4), "kelly_pct": round(vb.kelly, 4),
                                 "stake": round(vb.kelly * bankroll, 2)})
    df = pd.DataFrame(recs)
    return df.sort_values("edge", ascending=False).reset_index(drop=True) if len(df) else df


def events_from_live(sport_key: str = "soccer_fifa_world_cup") -> list[dict]:
    """Build scanner events from the live odds feed (needs ODDS_API_KEY)."""
    events = []
    for ev in oddsapi.odds(sport_key=sport_key, markets="h2h,totals"):
        b = oddsapi.best_h2h(ev)
        totals = _best_totals(ev)
        events.append({"home": ev.get("home_team"), "away": ev.get("away_team"),
                       "neutral": True,
                       "odds": {"Home": b.get("Home"), "Draw": b.get("Draw"), "Away": b.get("Away")},
                       "totals": totals})
    return events


def _best_totals(ev: dict) -> list[dict]:
    lines: dict[float, dict] = {}
    for bk in ev.get("bookmakers", []):
        for mk in bk.get("markets", []):
            if mk["key"] != "totals":
                continue
            for o in mk["outcomes"]:
                pt = o.get("point")
                if pt is None:
                    continue
                d = lines.setdefault(pt, {"line": pt, "over": 0, "under": 0})
                side = "over" if o["name"].lower().startswith("over") else "under"
                d[side] = max(d[side], o["price"])
    return list(lines.values())


def scan_all(predictor, events, **kw) -> pd.DataFrame:
    a = scan_1x2(predictor, events, **kw)
    b = scan_totals(predictor, events, **kw)
    out = pd.concat([a, b], ignore_index=True) if len(a) or len(b) else pd.DataFrame()
    return out.sort_values("edge", ascending=False).reset_index(drop=True) if len(out) else out
