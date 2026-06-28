"""WC Predictor — Streamlit interface.

Run with:  streamlit run wcpredictor/app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# `streamlit run` only puts this file's folder on sys.path, not the project
# root — so make the package importable no matter where the app is launched.
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import poisson

from wcpredictor import config
from wcpredictor.betting import (bankroll, betlog, book, oddsapi, odds as oddsmath,
                                 scanner, value)
from wcpredictor.data import fixtures, statsbomb, venues, weather
from wcpredictor.eval import observability as obs
from wcpredictor.features import elo as elo_mod
from wcpredictor.features import signals as sig
from wcpredictor.models import dixon_coles, explain
from wcpredictor.models.ensemble import VotingEnsemble, default_weights_from_backtest
from wcpredictor.models.ml_models import MLModels
from wcpredictor.models.predict import Predictor

st.set_page_config(page_title="WC 2026 Predictor", page_icon="⚽", layout="wide")
ROUND_COLS = ["p_R32", "p_R16", "p_QF", "p_SF", "p_final", "p_winner"]
ROUND_LABELS = ["R32", "R16", "QF", "SF", "Final", "Winner"]


# --- cached resources ----------------------------------------------------
@st.cache_resource(show_spinner="Loading model + ratings...")
def load_predictor() -> Predictor | None:
    from wcpredictor.data import results
    try:
        dc = dixon_coles.DixonColes.load()
    except FileNotFoundError:
        return None
    return Predictor(dc, elo_mod.build(results.load()))


@st.cache_resource(show_spinner="Loading ML models + ensemble...")
def load_ensemble() -> VotingEnsemble | None:
    pred = load_predictor()
    try:
        ml = MLModels.load()
    except FileNotFoundError:
        return None
    weights = {n: 1.0 / max(m["train_log_loss"], 1e-3) for n, m in ml.train_metrics.items()}
    weights.update({"DixonColes": 1.0, "Elo": 1.0})
    tot = sum(weights.values())
    weights = {k: v / tot for k, v in weights.items()}
    return VotingEnsemble(pred, ml, weights=weights)


@st.cache_data(show_spinner="Comparing all models on holdout...")
def model_leaderboard(cutoff: str) -> dict:
    from wcpredictor.eval import model_compare
    return model_compare.run(cutoff=cutoff)


@st.cache_data(show_spinner="Loading advanced-metric tables...")
def adv_team_table(year: int) -> pd.DataFrame:
    from wcpredictor.features import advanced
    return advanced.tournament_team_table(year)


@st.cache_data(show_spinner="Loading player metrics...")
def adv_player_table(year: int) -> pd.DataFrame:
    from wcpredictor.features import advanced
    return advanced.player_table(year)


@st.cache_data(show_spinner=False)
def sb_matches(year: int) -> pd.DataFrame:
    return statsbomb.matches(year)


@st.cache_data(show_spinner=False)
def load_fixtures() -> pd.DataFrame:
    return fixtures.world_cup_2026()


@st.cache_data(show_spinner="Simulating the tournament...")
def run_sim(iterations: int) -> pd.DataFrame:
    from wcpredictor.sim.tournament import TournamentSimulator
    return TournamentSimulator(load_predictor()).run(iterations=iterations)


@st.cache_data(show_spinner="Running ablation sims...")
def run_ablation(iterations: int) -> pd.DataFrame:
    return obs.sim_ablation(load_predictor(), iterations=iterations)


@st.cache_data(show_spinner=False)
def pred_health() -> pd.DataFrame:
    return obs.prediction_health(load_predictor())


# --- chart helpers -------------------------------------------------------
def score_heatmap(matrix, home, away, top=6):
    m = matrix[: top + 1, : top + 1]
    fig = go.Figure(go.Heatmap(
        z=m, x=[str(i) for i in range(top + 1)], y=[str(i) for i in range(top + 1)],
        colorscale="Tealgrn", colorbar=dict(title="P"),
        hovertemplate=f"{home} %{{y}}-%{{x}} {away}<br>%{{z:.1%}}<extra></extra>"))
    fig.update_layout(xaxis_title=f"{away} goals", yaxis_title=f"{home} goals",
                      height=360, margin=dict(l=10, r=10, t=10, b=10))
    return fig


def prob_bar(h, d, a, hn, an):
    fig = go.Figure()
    fig.add_bar(x=[h], y=["1X2"], orientation="h", name=hn, marker_color="#2a9d8f",
                text=f"{h:.0%}", textposition="inside")
    fig.add_bar(x=[d], y=["1X2"], orientation="h", name="Draw", marker_color="#e9c46a",
                text=f"{d:.0%}", textposition="inside")
    fig.add_bar(x=[a], y=["1X2"], orientation="h", name=an, marker_color="#e76f51",
                text=f"{a:.0%}", textposition="inside")
    fig.update_layout(barmode="stack", height=110, showlegend=True,
                      margin=dict(l=10, r=10, t=10, b=10),
                      xaxis=dict(range=[0, 1], tickformat=".0%"))
    return fig


def goals_curve(exp_h, exp_a, home, away):
    ks = np.arange(0, 8)
    fig = go.Figure()
    fig.add_bar(x=ks, y=poisson.pmf(ks, exp_h), name=home, marker_color="#2a9d8f", opacity=0.75)
    fig.add_bar(x=ks, y=poisson.pmf(ks, exp_a), name=away, marker_color="#e76f51", opacity=0.75)
    fig.update_layout(barmode="group", height=300, xaxis_title="Goals scored",
                      yaxis_title="Probability", margin=dict(l=10, r=10, t=10, b=10))
    return fig


def over_under_curve(matrix):
    i = np.arange(matrix.shape[0])[:, None]
    j = np.arange(matrix.shape[1])[None, :]
    totals = i + j
    lines = np.arange(0.5, 6.6, 1.0)
    over = [float(matrix[totals > L].sum()) for L in lines]
    fig = go.Figure(go.Scatter(x=lines, y=over, mode="lines+markers",
                               line=dict(color="#264653", width=3),
                               fill="tozeroy", fillcolor="rgba(38,70,83,0.1)"))
    fig.update_layout(height=300, xaxis_title="Total goals line",
                      yaxis_title="P(over)", yaxis=dict(tickformat=".0%", range=[0, 1]),
                      margin=dict(l=10, r=10, t=10, b=10))
    return fig


def xg_waterfall(components, title, final_xg):
    names = [c["name"] for c in components]
    vals = [c["log_effect"] for c in components]
    fig = go.Figure(go.Waterfall(
        orientation="v", measure=["relative"] * len(vals),
        x=names, y=vals, connector={"line": {"color": "#999"}},
        decreasing={"marker": {"color": "#e76f51"}},
        increasing={"marker": {"color": "#2a9d8f"}},
        text=[f"×{c['multiplier']:.2f}" for c in components], textposition="outside"))
    fig.update_layout(title=f"{title} — xG = {final_xg:.2f} (log-goal contributions)",
                      height=340, margin=dict(l=10, r=10, t=40, b=80),
                      yaxis_title="log(goals) effect")
    return fig


def tornado(sensitivity_rows):
    rows = [r for r in sensitivity_rows if r["factor"] != "Full model"]
    rows.sort(key=lambda r: abs(r["delta"]))
    fig = go.Figure(go.Bar(
        x=[r["delta"] for r in rows], y=[r["factor"] for r in rows], orientation="h",
        marker_color=["#2a9d8f" if r["delta"] >= 0 else "#e76f51" for r in rows],
        text=[f"{r['delta']:+.1%}" for r in rows], textposition="outside"))
    fig.update_layout(height=320, xaxis_title="Δ P(home win) vs full model",
                      xaxis=dict(tickformat="+.0%"), margin=dict(l=10, r=10, t=10, b=10))
    return fig


def round_progression(sim_df, n=12):
    top = sim_df.head(n)
    z = top[ROUND_COLS].to_numpy()
    fig = go.Figure(go.Heatmap(
        z=z, x=ROUND_LABELS, y=top["team"], colorscale="Viridis",
        text=[[f"{v:.0%}" for v in row] for row in z], texttemplate="%{text}",
        colorbar=dict(title="P"),
        hovertemplate="%{y} reaches %{x}: %{z:.1%}<extra></extra>"))
    fig.update_layout(height=460, yaxis=dict(autorange="reversed"),
                      margin=dict(l=10, r=10, t=10, b=10))
    return fig


def members_chart(members, home, away):
    names = list(members)
    fig = go.Figure()
    for idx, (label, color) in enumerate([(home, "#2a9d8f"), ("Draw", "#e9c46a"), (away, "#e76f51")]):
        fig.add_bar(x=names, y=[members[n][idx] for n in names], name=label, marker_color=color)
    fig.update_layout(barmode="group", height=340, yaxis=dict(tickformat=".0%"),
                      margin=dict(l=10, r=10, t=10, b=10), legend_orientation="h")
    return fig


def convergence_chart(conv_df, n=15):
    d = conv_df.sort_values("p_winner", ascending=False).head(n)
    fig = go.Figure(go.Scatter(
        x=d["p_winner"], y=d["team"], mode="markers",
        marker=dict(size=9, color="#264653"),
        error_x=dict(type="data", symmetric=False,
                     array=d["ci_high"] - d["p_winner"],
                     arrayminus=d["p_winner"] - d["ci_low"], color="#e76f51")))
    fig.update_layout(height=460, yaxis=dict(autorange="reversed"),
                      xaxis_title="Win probability (95% Monte-Carlo CI)",
                      xaxis=dict(tickformat=".1%"), margin=dict(l=10, r=10, t=10, b=10))
    return fig


# --- app -----------------------------------------------------------------
st.title("⚽ World Cup 2026 — Match & Tournament Predictor")
predictor = load_predictor()
if predictor is None:
    st.error("No fitted model found. Run `python -m wcpredictor.pipeline build` first.")
    st.stop()

fx = load_fixtures()
teams = fixtures.teams()

tab_match, tab_bet, tab_fixtures, tab_sim, tab_adv, tab_ratings, tab_obs = st.tabs(
    ["🎯 Match Predictor", "💰 Betting", "📅 Fixtures", "🏆 Tournament Sim",
     "📈 Advanced (xG, PPDA…)", "📊 Team Ratings", "🔬 Observability"])

# === Match Predictor ===
with tab_match:
    c1, c2, c3 = st.columns([3, 3, 2])
    home = c1.selectbox("Home / Team A", teams,
                        index=teams.index("Brazil") if "Brazil" in teams else 0)
    away = c2.selectbox("Away / Team B", teams,
                        index=teams.index("France") if "France" in teams else 1)
    neutral = c3.checkbox("Neutral venue", value=True)

    if home == away:
        st.warning("Pick two different teams.")
        st.stop()

    # --- togglable data signals -----------------------------------------
    # Auto-detect the scheduled fixture (for venue/date), else let the user pick.
    match_row = fx[((fx.home_team == home) & (fx.away_team == away)) |
                   ((fx.home_team == away) & (fx.away_team == home))]
    cfg = sig.SignalConfig()
    with st.expander("⚙️ Data signals — venue, weather, altitude, travel, surface, recent form (toggle each)"):
        venue_cities = list(venues.VENUES)
        default_city = match_row.iloc[0]["city"] if len(match_row) else venue_cities[0]
        sc1, sc2, sc3 = st.columns(3)
        city = sc1.selectbox("Venue", venue_cities,
                             index=venue_cities.index(default_city) if default_city in venue_cities else 0)
        default_date = match_row.iloc[0]["date"].date() if len(match_row) else pd.Timestamp("2026-06-11").date()
        mdate = sc2.date_input("Match date", value=default_date)
        cfg.kickoff_hour = sc3.slider("Kick-off (local hour)", 11, 22, 18)
        st.caption(venues.surface_note(city))

        t1, t2, t3, t4 = st.columns(4)
        cfg.weather_heat = t1.checkbox("Weather / heat / humidity", value=False)
        cfg.altitude = t2.checkbox("Altitude", value=True)
        cfg.travel = t3.checkbox("Travel fatigue", value=False)
        cfg.surface = t4.checkbox("Pitch surface", value=True)
        t5, t6 = st.columns(2)
        cfg.recent_form = t5.checkbox("Recent form (recency)", value=True)
        cfg.injuries = t6.checkbox("Injuries (needs API key)", value=False)
        r1, r2 = st.columns(2)
        cfg.recency_strength = r1.slider("Recency emphasis", 0.0, 1.0, 0.5, 0.05,
                                         help="How strongly to weight the last few games")
        cfg.recent_window = r2.slider("Recent-form window (matches)", 3, 10, 5)
        st.caption("Market prices are handled in the 💰 Betting tab (de-vig + edge), not here.")

    cty = match_row.iloc[0]["country"] if len(match_row) else (
        venues.VENUES[city].get("country", "United States"))
    fixture_row = {"city": city, "country": cty,
                   "date": pd.Timestamp(mdate), "neutral": neutral}

    sig_hm, sig_am, sig_rows = sig.compute(home, away, fixture_row, cfg)
    base_pred = predictor.predict(home, away, neutral=neutral)
    pred = predictor.predict(home, away, neutral=neutral,
                             home_xg_mult=sig_hm, away_xg_mult=sig_am)
    s = pred.summary()
    h, d, a = pred.blended_1x2

    if sig_rows:
        bh, bd, ba = base_pred.blended_1x2
        st.caption(f"**Signals applied** → home xG ×{sig_hm:.3f}, away xG ×{sig_am:.3f}  ·  "
                   f"base {bh:.0%}/{bd:.0%}/{ba:.0%} → adjusted {h:.0%}/{d:.0%}/{a:.0%}")
        st.dataframe(pd.DataFrame(sig_rows), width="stretch", hide_index=True)

    st.plotly_chart(prob_bar(h, d, a, home, away), width="stretch")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric(f"{home} win", f"{h:.1%}")
    m2.metric("Draw", f"{d:.1%}")
    m3.metric(f"{away} win", f"{a:.1%}")
    m4.metric("Most likely", s["most_likely_score"])
    m5.metric("Total xG", f"{s['exp_home_goals'] + s['exp_away_goals']:.2f}")

    left, right = st.columns(2)
    left.subheader("Scoreline distribution")
    left.plotly_chart(score_heatmap(pred.markets.matrix, home, away), width="stretch")
    right.subheader("Goal distributions")
    right.plotly_chart(goals_curve(s["exp_home_goals"], s["exp_away_goals"], home, away),
                       width="stretch")

    l2, r2 = st.columns(2)
    l2.subheader("Over/Under curve")
    l2.plotly_chart(over_under_curve(pred.markets.matrix), width="stretch")
    r2.subheader("Markets")
    r2.write(f"**xG** — {home}: {s['exp_home_goals']} · {away}: {s['exp_away_goals']}")
    r2.write(f"**Over 2.5 goals:** {s['over_2.5']:.0%}  |  **BTTS:** {s['btts_yes']:.0%}")
    r2.table(pd.DataFrame(s["top_scores"], columns=["Score", "Prob"])
             .assign(Prob=lambda x: (x.Prob * 100).round(1).astype(str) + "%"))
    # --- attribution / explainability ---
    st.divider()
    st.subheader("🔍 Why this prediction? — effect of each data point")
    dec = explain.decompose(predictor, home, away, neutral=neutral,
                            home_xg_mult=sig_hm, away_xg_mult=sig_am)
    w1, w2 = st.columns(2)
    w1.plotly_chart(xg_waterfall(dec["home"]["components"], home, dec["home"]["xg"]),
                    width="stretch")
    w2.plotly_chart(xg_waterfall(dec["away"]["components"], away, dec["away"]["xg"]),
                    width="stretch")

    e1, e2 = st.columns([2, 3])
    with e1:
        st.caption("**Model blend** (Dixon-Coles vs Elo)")
        b = dec["blend"]
        blend_df = pd.DataFrame({
            "Source": [f"Dixon-Coles ({b['dc_weight']:.0%})",
                       f"Elo ({b['elo_weight']:.0%})", "Blended (final)"],
            home: [b["dc_1x2"][0], b["elo_1x2"][0], b["blended_1x2"][0]],
            "Draw": [b["dc_1x2"][1], b["elo_1x2"][1], b["blended_1x2"][1]],
            away: [b["dc_1x2"][2], b["elo_1x2"][2], b["blended_1x2"][2]],
        })
        fig = go.Figure()
        for col, color in [(home, "#2a9d8f"), ("Draw", "#e9c46a"), (away, "#e76f51")]:
            fig.add_bar(x=blend_df["Source"], y=blend_df[col], name=col, marker_color=color)
        fig.update_layout(barmode="group", height=300, yaxis=dict(tickformat=".0%"),
                          margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Elo: {home} {dec['elo']['home_elo']} vs {away} "
                   f"{dec['elo']['away_elo']} (gap {dec['elo']['diff']:+})")
    with e2:
        st.caption("**Sensitivity** — how P(home win) moves when each lever flips")
        st.plotly_chart(tornado(explain.sensitivity(predictor, home, away, neutral)),
                        width="stretch")

    # --- multi-model voting ---
    st.divider()
    st.subheader("🤖 Models & voting — five techniques, one ensemble")
    ens = load_ensemble()
    if ens is None:
        st.info("ML models not found. Run `python -m wcpredictor.pipeline build` to train them.")
    else:
        vmethod = st.radio("Voting method", ["weighted", "soft"], horizontal=True,
                           help="weighted = sharper models (lower backtest log-loss) count more; "
                                "soft = simple average")
        vote = ens.vote(home, away, neutral=neutral, method=vmethod)
        members = dict(vote["members"])
        members["⭐ Ensemble"] = vote["ensemble"]
        mv1, mv2 = st.columns([3, 2])
        mv1.caption("Each model's 1X2 vs the ensemble (rightmost).")
        mv1.plotly_chart(members_chart(members, home, away), width="stretch")
        with mv2:
            eh, ed, ea = vote["ensemble"]
            st.metric(f"Ensemble — {home}", f"{eh:.1%}")
            st.metric("Ensemble — Draw", f"{ed:.1%}")
            st.metric(f"Ensemble — {away}", f"{ea:.1%}")
            hv = vote["hard_votes"]
            st.caption(f"**Hard-vote tally:** {home} {hv['home']} · Draw {hv['draw']} · "
                       f"{away} {hv['away']}  →  model agreement {vote['agreement']:.0%}")
        wdf = pd.DataFrame({"model": list(vote["weights"]),
                            "weight": list(vote["weights"].values())})
        figw = px.bar(wdf.sort_values("weight"), x="weight", y="model", orientation="h",
                      height=240, color_discrete_sequence=["#264653"])
        figw.update_layout(margin=dict(l=10, r=10, t=10, b=10),
                           xaxis_title="Voting weight", yaxis_title="")
        st.caption("Voting weights (∝ 1 / backtest log-loss):")
        st.plotly_chart(figw, width="stretch")

    st.divider()
    if st.button("📝 Generate AI match preview (manager tactics, players, injuries)"):
        from wcpredictor.generative import llm, previews
        if not llm.available():
            st.info("Set ANTHROPIC_API_KEY to enable AI previews.")
        else:
            with st.spinner("Researching teams and writing preview..."):
                text = previews.match_preview(pred)
            st.markdown(text or "_Preview unavailable._")

# === Fixtures ===
with tab_fixtures:
    st.subheader("WC 2026 schedule & quick predictions")
    upcoming = fixtures.upcoming()
    st.caption(f"{len(upcoming)} upcoming fixtures.")
    rows = []
    for r in upcoming.itertuples(index=False):
        p = predictor.predict(r.home_team, r.away_team, neutral=bool(r.neutral))
        hh, dd, aa = p.blended_1x2
        rows.append({"Date": r.date.date(), "Home": r.home_team, "Away": r.away_team,
                     "Venue": r.city, "Home%": f"{hh:.0%}", "Draw%": f"{dd:.0%}",
                     "Away%": f"{aa:.0%}", "Score": p.markets.top_scores[0][0]})
    st.dataframe(pd.DataFrame(rows), width="stretch", height=560)

# === Tournament Sim ===
with tab_sim:
    st.subheader("Monte Carlo tournament simulation")
    iters = st.select_slider("Iterations", [2000, 5000, 10000, 20000, 50000], value=10000)
    if st.button("Run simulation", type="primary"):
        st.session_state["sim"] = run_sim(iters)
        st.session_state["sim_iters"] = iters

    if "sim" in st.session_state:
        res = st.session_state["sim"]
        n_it = st.session_state["sim_iters"]
        summ = obs.sim_summary(res)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Favourite", summ["favourite"], f"{summ['favourite_prob']:.1%}")
        k2.metric("Effective contenders", summ["effective_contenders"])
        k3.metric("Top-5 prob mass", f"{summ['probability_mass_top5']:.0%}")
        k4.metric("Field uncertainty", f"{summ['entropy_ratio']:.0%}")

        top = res.head(20)
        fig = go.Figure(go.Bar(x=top["p_winner"] * 100, y=top["team"], orientation="h",
                               marker_color="#264653",
                               text=[f"{x:.1%}" for x in top["p_winner"]],
                               textposition="outside"))
        fig.update_layout(height=560, yaxis=dict(autorange="reversed"),
                          xaxis_title="Win probability (%)", margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")

        g1, g2 = st.columns(2)
        g1.subheader("Run progression (reach each round)")
        g1.plotly_chart(round_progression(res), width="stretch")
        g2.subheader("Monte-Carlo convergence")
        g2.caption("95% confidence interval on each win probability — wider = noisier estimate.")
        g2.plotly_chart(convergence_chart(obs.sim_convergence(res, n_it)),
                        width="stretch")

        st.divider()
        st.subheader("🧪 Effect of each data point on the simulation (ablation)")
        st.caption("Each variant removes one information source from the goals model and "
                   "re-runs the whole tournament. The gap to 'Full model' is that data "
                   "point's contribution to a team's title odds.")
        if st.button("Run ablation study (~15s)"):
            abl = run_ablation(3000)
            melted = abl.melt(id_vars="team", var_name="Variant", value_name="p_winner")
            figa = px.bar(melted, x="team", y="p_winner", color="Variant",
                          barmode="group", height=460)
            figa.update_layout(yaxis=dict(tickformat=".1%"), xaxis_title="",
                               margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(figa, width="stretch")
            show = abl.copy()
            for c in show.columns[1:]:
                show[c] = (show[c] * 100).round(2).astype(str) + "%"
            st.dataframe(show, width="stretch")

        with st.expander("Full simulation table"):
            full = res.copy()
            for c in ROUND_COLS:
                full[c] = (full[c] * 100).round(1).astype(str) + "%"
            st.dataframe(full, width="stretch", height=400)

# === Advanced Metrics (StatsBomb) ===
with tab_adv:
    st.subheader("📈 Advanced football metrics — from StatsBomb event data")
    st.caption("xG · npxG · PPDA (pressing) · field tilt · progressive passes · shot maps · "
               "pass networks · player radars — computed from free open event data.")
    year = st.radio("World Cup", [2022, 2018], horizontal=True)
    try:
        tt = adv_team_table(year)
        pt = adv_player_table(year)
        mt = sb_matches(year)
    except Exception as e:
        st.warning(f"Run `python -m wcpredictor.pipeline advanced {year}` to build the tables. ({e})")
        st.stop()

    sub_team, sub_match, sub_player = st.tabs(["🛡 Team profiles", "⚽ Match analysis", "👤 Player radars"])

    # --- team profiles ---
    with sub_team:
        from wcpredictor.viz import pitch as viz
        team_sel = st.selectbox("Team", tt["team"].tolist())
        row = tt[tt["team"] == team_sel].iloc[0]
        cA, cB, cC, cD, cE = st.columns(5)
        cA.metric("xG / match", f"{row['xg']:.2f}")
        cB.metric("xGA / match", f"{row['xga']:.2f}")
        cC.metric("Possession", f"{row['possession']:.0f}%")
        cD.metric("PPDA (press)", f"{row['ppda']:.1f}", help="Lower = more aggressive pressing")
        cE.metric("Field tilt", f"{row['field_tilt']:.0f}%")
        p1, p2 = st.columns([1, 1])
        with p1:
            fig = viz.team_pizza(tt, team_sel)
            if fig:
                st.pyplot(fig, width="stretch")
        with p2:
            st.caption("**xG vs xGA** — attack (right) vs defence (up). Dashed lines = tournament average.")
            st.pyplot(viz.scatter_xg(tt), width="stretch")
        st.markdown("##### Full team metric table")
        st.dataframe(tt, width="stretch", height=360)

    # --- match analysis ---
    with sub_match:
        from wcpredictor.viz import pitch as viz
        mt2 = mt.copy()
        mt2["label"] = (mt2["home_team"] + " " + mt2["home_score"].astype("Int64").astype(str)
                        + "–" + mt2["away_score"].astype("Int64").astype(str) + " "
                        + mt2["away_team"] + "  (" + mt2["stage"] + ")")
        choice = st.selectbox("Match", mt2["label"].tolist(),
                              index=len(mt2) - 1)
        mrow = mt2[mt2["label"] == choice].iloc[0]
        side = st.radio("Team", [mrow["home_team"], mrow["away_team"]], horizontal=True)
        with st.spinner("Drawing shot map & pass network..."):
            mm1, mm2 = st.columns(2)
            mm1.pyplot(viz.shot_map(int(mrow["match_id"]), side), width="stretch")
            mm2.pyplot(viz.pass_network(int(mrow["match_id"]), side), width="stretch")
        with st.expander("Match metric breakdown (both teams)"):
            from wcpredictor.features import advanced
            mm = advanced.team_match_metrics(int(mrow["match_id"]))
            st.dataframe(pd.DataFrame(mm).T, width="stretch")

    # --- player radars ---
    with sub_player:
        from wcpredictor.viz import pitch as viz
        pool = pt[pt["matches"] >= 2]
        pteam = st.selectbox("Filter by team", ["All"] + sorted(pool["team"].unique()))
        subset = pool if pteam == "All" else pool[pool["team"] == pteam]
        if subset.empty:
            st.warning("No players with 2+ matches for this team.")
            st.stop()
        player_sel = st.selectbox("Player", subset["player"].tolist())
        pc1, pc2 = st.columns([1, 1])
        with pc1:
            fig = viz.player_pizza(pt, player_sel)
            if fig:
                st.pyplot(fig, width="stretch")
        with pc2:
            prow = pt[pt["player"] == player_sel].iloc[0]
            st.markdown(f"#### {player_sel}")
            st.write(f"**Team:** {prow['team']} · **Matches:** {prow['matches']}")
            st.write(f"**Goals:** {int(prow['goals'])} · **xG:** {prow['xg']:.2f} · **Assists:** {int(prow['assists'])}")
            st.write(f"**xG/match:** {prow['xg_per_match']:.2f}")
            st.write(f"**Prog passes/match:** {prow['prog_passes_per_match']:.2f}")
            st.write(f"**Key passes/match:** {prow['key_passes_per_match']:.2f}")
            st.write(f"**Dribbles/match:** {prow['dribbles_per_match']:.2f}")
            st.write(f"**Pressures/match:** {prow['pressures_per_match']:.1f}")

        st.markdown("##### Action heatmap")
        hcol1, hcol2 = st.columns([3, 1])
        scope = hcol2.radio("Scope", ["Whole tournament", "Single match"], key="hm_scope")
        from wcpredictor.features import advanced as advmod
        with st.spinner("Building heatmap..."):
            if scope == "Single match":
                pmids = statsbomb.team_match_ids_for_player(player_sel, year)
                if pmids:
                    pmt = sb_matches(year)
                    pmt = pmt[pmt["match_id"].isin(pmids)]
                    lab = hcol2.selectbox("Match", pmt["home_team"] + " v " + pmt["away_team"])
                    mid = pmt.iloc[(pmt["home_team"] + " v " + pmt["away_team"]).tolist().index(lab)]["match_id"]
                    locs = advmod.located_events(int(mid), player_sel)
                else:
                    locs = pd.DataFrame(columns=["x", "y"])
            else:
                locs = advmod.player_locations(player_sel, year)
            hcol1.pyplot(viz.player_heatmap(locs, player_sel.split()[-1]),
                         width="stretch")

        st.markdown("##### Top players by xG")
        st.dataframe(pt.head(40), width="stretch", height=340)


# === Betting ===
with tab_bet:
    st.subheader("💰 Betting — fair odds, value & staking")
    st.caption("The model's full scoreline distribution → fair (no-vig) odds for every "
               "market. Enter the bookmaker's price to see edge, expected value and the "
               "Kelly stake. Educational tool — bet responsibly.")
    bsub = st.tabs(["📌 Recommendations", "🎯 Value finder", "📋 All markets",
                    "🃏 Model odds card", "🔁 Odds converter", "📈 Staking simulator",
                    "📒 Bet log"])

    # --- recommendations (which bets to place) ---
    with bsub[0]:
        st.markdown("##### Find value bets across fixtures")
        st.caption("Enter each book's odds (or fetch live), and the model ranks every "
                   "positive-edge bet with a Kelly stake. A positive edge means the model "
                   "disagrees with the book — a *candidate*, not a guaranteed winner.")
        rc1, rc2, rc3, rc4 = st.columns(4)
        rbankroll = rc1.number_input("Bankroll ($)", 10.0, 1e7, 1000.0, 50.0, key="rec_bank")
        rkelly = rc2.slider("Kelly fraction", 0.0, 1.0, 0.25, 0.05, key="rec_kelly")
        rmin = rc3.slider("Min edge %", 0.0, 20.0, 3.0, 0.5, key="rec_min") / 100
        rdevig = rc4.selectbox("De-vig", ["multiplicative", "shin"], key="rec_devig")

        events = []
        if oddsapi.available() and st.button("📡 Scan LIVE bookmaker odds"):
            events = scanner.events_from_live()
            st.caption(f"Pulled {len(events)} live events from The Odds API.")
        else:
            st.caption("Fill in the bookmaker decimal odds for the matches you want to bet "
                       "(leave blank to skip). Then press **Scan**." +
                       ("" if oddsapi.available() else
                        "  ·  Add `ODDS_API_KEY` to `.env` to auto-fetch live odds instead."))
            upcoming = fixtures.upcoming().head(40)
            editor_df = pd.DataFrame({
                "Home": upcoming["home_team"].values, "Away": upcoming["away_team"].values,
                "Home odds": [None] * len(upcoming), "Draw odds": [None] * len(upcoming),
                "Away odds": [None] * len(upcoming)})
            edited = st.data_editor(editor_df, width="stretch", height=320,
                                    disabled=["Home", "Away"], key="odds_editor")
            if st.button("🔎 Scan entered odds", type="primary"):
                def _num(v):
                    if v is None:
                        return None
                    try:
                        f = float(v)
                    except (TypeError, ValueError):
                        return None
                    return f if f > 1.0 else None
                for rec in edited.to_dict("records"):
                    o = {"Home": _num(rec["Home odds"]), "Draw": _num(rec["Draw odds"]),
                         "Away": _num(rec["Away odds"])}
                    if any(v for v in o.values()):
                        events.append({"home": rec["Home"], "away": rec["Away"],
                                       "neutral": True, "odds": o})

        if events:
            recs = scanner.scan_1x2(predictor, events, bankroll=rbankroll,
                                    kelly_frac=rkelly, min_edge=rmin, devig=rdevig)
            st.session_state["recs"] = recs
        recs = st.session_state.get("recs")
        if recs is not None and len(recs):
            st.success(f"**{len(recs)} value bet(s) found.** Ranked by edge; stake = "
                       f"{rkelly:.0%} Kelly of ${rbankroll:,.0f} bankroll.")
            show = recs.copy()
            show["edge"] = (show["edge"] * 100).round(1).astype(str) + "%"
            show["model_prob"] = (show["model_prob"] * 100).round(0).astype(str) + "%"
            show["fair_mkt_prob"] = (show["fair_mkt_prob"] * 100).round(0).astype(str) + "%"
            show["stake"] = "$" + show["stake"].round(0).astype(int).astype(str)
            st.dataframe(show[["match", "selection", "odds", "model_prob", "fair_mkt_prob",
                               "edge", "stake"]], width="stretch", hide_index=True)
            if st.button("➕ Add these to my bet log"):
                betlog.add([{"date": str(pd.Timestamp.now().date()), "match": r.match,
                             "market": r.market, "selection": r.selection, "odds": r.odds,
                             "model_prob": r.model_prob, "stake": r.stake, "result": "pending"}
                            for r in recs.itertuples(index=False)])
                st.success(f"Logged {len(recs)} bets. See the 📒 Bet log tab to settle them.")
        elif recs is not None:
            st.info("No bets cleared your minimum-edge threshold at those prices.")

    # --- value finder ---
    with bsub[1]:
        bc1, bc2, bc3 = st.columns([3, 3, 2])
        bh = bc1.selectbox("Team A (home)", teams, key="bet_h",
                           index=teams.index("Brazil") if "Brazil" in teams else 0)
        ba = bc2.selectbox("Team B (away)", teams, key="bet_a",
                           index=teams.index("Argentina") if "Argentina" in teams else 1)
        bneutral = bc3.checkbox("Neutral", value=True, key="bet_neutral")
        if bh == ba:
            st.warning("Pick two different teams."); st.stop()
        bp = predictor.predict(bh, ba, neutral=bneutral)
        r = book.result_1x2(bp.markets.matrix)
        model = {bh: r["Home"], "Draw": r["Draw"], ba: r["Away"]}

        st.markdown("##### Enter the bookmaker's decimal odds")
        oc1, oc2, oc3, oc4 = st.columns(4)
        live = {}
        if oddsapi.available():
            if oc4.button("Fetch live odds"):
                for ev in oddsapi.odds():
                    if {ev.get("home_team"), ev.get("away_team")} == {bh, ba}:
                        b = oddsapi.best_h2h(ev)
                        live = {bh: b.get("Home"), "Draw": b.get("Draw"), ba: b.get("Away")}
        oh = oc1.number_input(f"{bh} odds", 1.01, 100.0,
                              float(live.get(bh) or round(oddsmath.fair_odds(r["Home"]) * 1.05, 2)), 0.05)
        od = oc2.number_input("Draw odds", 1.01, 100.0,
                              float(live.get("Draw") or round(oddsmath.fair_odds(r["Draw"]) * 1.05, 2)), 0.05)
        oa = oc3.number_input(f"{ba} odds", 1.01, 100.0,
                              float(live.get(ba) or round(oddsmath.fair_odds(r["Away"]) * 1.05, 2)), 0.05)
        book_odds = {bh: oh, "Draw": od, ba: oa}

        sk1, sk2, sk3 = st.columns(3)
        bankroll_amt = sk1.number_input("Bankroll ($)", 10.0, 1_000_000.0, 1000.0, 50.0)
        kfrac = sk2.slider("Kelly fraction", 0.0, 1.0, 0.25, 0.05,
                           help="Fraction of full Kelly (1/4 is common to cut variance)")
        devig = sk3.selectbox("De-vig method", ["multiplicative", "shin"])

        over = oddsmath.overround(list(book_odds.values()))
        st.caption(f"Book overround (margin): **{over:.1%}**  ·  de-vig: {devig}")
        fair_probs = oddsmath.remove_vig(list(book_odds.values()), method=devig)
        fair_map = dict(zip(book_odds, fair_probs))
        rows = []
        for sel in book_odds:
            vb = value.evaluate(sel, model[sel], book_odds[sel], fair_map[sel], kfrac)
            rows.append({"Selection": sel, "Model %": f"{vb.model_prob:.1%}",
                         "Fair mkt %": f"{vb.fair_market_prob:.1%}",
                         "Book odds": vb.book_odds, "Model fair odds": round(oddsmath.fair_odds(vb.model_prob), 2),
                         "Edge (EV)": f"{vb.edge:+.1%}", "Kelly stake": f"${vb.kelly*bankroll_amt:,.0f}",
                         "Value": "✅" if vb.edge > 0 else ""})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        best = max((value.evaluate(s, model[s], book_odds[s], fair_map[s], kfrac) for s in book_odds),
                   key=lambda v: v.edge)
        if best.edge > 0:
            st.success(f"**Best value:** {best.selection} @ {best.book_odds} — edge {best.edge:+.1%}, "
                       f"recommended stake ${best.kelly*bankroll_amt:,.0f} "
                       f"({best.kelly:.1%} of bankroll, {kfrac:.0%} Kelly)")
        else:
            st.info("No positive-edge bet on the 1X2 market at these prices — the book is ahead.")

    # --- all markets ---
    with bsub[2]:
        mk = book.all_markets(bp.markets.matrix, bh, ba)
        st.caption(f"Model fair odds for **{bh} vs {ba}** across every market (no margin).")
        which = st.selectbox("Market", list(mk))
        st.dataframe(pd.DataFrame(mk[which]).rename(
            columns={"selection": "Selection", "prob": "Model prob", "fair_odds": "Fair odds"}),
            width="stretch", hide_index=True)

    # --- model odds card (all fixtures) ---
    with bsub[3]:
        st.caption("The model's 1X2 fair odds for every upcoming WC2026 fixture — your own 'book'.")
        cardrows = []
        for r in fixtures.upcoming().itertuples(index=False):
            pp = predictor.predict(r.home_team, r.away_team, neutral=bool(r.neutral))
            res = book.result_1x2(pp.markets.matrix)
            cardrows.append({"Date": r.date.date(), "Home": r.home_team, "Away": r.away_team,
                             "Home odds": round(oddsmath.fair_odds(res["Home"]), 2),
                             "Draw odds": round(oddsmath.fair_odds(res["Draw"]), 2),
                             "Away odds": round(oddsmath.fair_odds(res["Away"]), 2),
                             "O2.5": round(oddsmath.fair_odds(
                                 sum(c for (i, j), c in np.ndenumerate(pp.markets.matrix) if i + j > 2)), 2)})
        st.dataframe(pd.DataFrame(cardrows), width="stretch", height=520)
        if not oddsapi.available():
            st.caption("ℹ️ Set `ODDS_API_KEY` to auto-compare these against live bookmaker prices "
                       "and surface value bets.")

    # --- odds converter ---
    with bsub[4]:
        st.caption("Convert between odds formats and implied probability.")
        fmt = st.radio("Input format", ["Decimal", "American", "Fractional", "Probability %"],
                       horizontal=True)
        if fmt == "Decimal":
            dec = st.number_input("Decimal odds", 1.01, 1000.0, 2.50, 0.05)
        elif fmt == "American":
            am = st.number_input("American odds", -100000.0, 100000.0, 150.0, 5.0)
            dec = oddsmath.american_to_decimal(am)
        elif fmt == "Fractional":
            fc1, fc2 = st.columns(2)
            num = fc1.number_input("Numerator", 1.0, 1000.0, 3.0)
            den = fc2.number_input("Denominator", 1.0, 1000.0, 2.0)
            dec = oddsmath.fractional_to_decimal(num, den)
        else:
            pc = st.number_input("Probability %", 0.1, 99.9, 40.0, 0.5)
            dec = oddsmath.prob_to_decimal(pc / 100)
        cc1, cc2, cc3 = st.columns(3)
        cc1.metric("Decimal", f"{dec:.3f}")
        cc2.metric("American", f"{oddsmath.decimal_to_american(dec):+.0f}")
        cc3.metric("Implied prob", f"{oddsmath.decimal_to_prob(dec):.1%}")

    # --- staking simulator ---
    with bsub[5]:
        st.caption("If you held a fixed edge over many bets, how would the bankroll behave? "
                   "Compares flat vs fractional-Kelly staking across simulated paths.")
        zc1, zc2, zc3, zc4 = st.columns(4)
        sim_edge = zc1.slider("Your edge per bet", 0.0, 0.20, 0.05, 0.01)
        sim_odds = zc2.slider("Avg decimal odds", 1.5, 5.0, 2.4, 0.1)
        n_bets = zc3.slider("Number of bets", 20, 1000, 200, 20)
        kf = zc4.slider("Kelly fraction", 0.05, 1.0, 0.25, 0.05, key="simkelly")
        if st.button("Simulate 300 bankroll paths"):
            true_p = (1 + sim_edge) / sim_odds  # implied win prob giving that edge
            rng = np.random.default_rng(0)
            flat_finals, kelly_finals, kcurve = [], [], None
            for path in range(300):
                won = rng.random(n_bets) < true_p
                dfb = pd.DataFrame({"odds": sim_odds, "model_prob": true_p, "won": won})
                f = bankroll.settle(dfb, staking="flat", flat_stake=10.0)
                k = bankroll.settle(dfb, staking="kelly", kelly_frac=kf)
                flat_finals.append(f["final_bankroll"]); kelly_finals.append(k["final_bankroll"])
                if path == 0:
                    kcurve = k["curve"]
            mc1, mc2 = st.columns(2)
            mc1.metric("Flat — median final", f"${np.median(flat_finals):,.0f}",
                       f"bust risk {np.mean(np.array(flat_finals) < 20):.0%}")
            mc2.metric(f"{kf:.0%}-Kelly — median final", f"${np.median(kelly_finals):,.0f}",
                       f"bust risk {np.mean(np.array(kelly_finals) < 20):.0%}")
            figk = go.Figure()
            figk.add_scatter(y=kcurve, mode="lines", line=dict(color="#2a9d8f"), name="Sample path")
            figk.update_layout(height=320, xaxis_title="Bet number", yaxis_title="Bankroll ($)",
                               margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(figk, width="stretch")
            st.caption("Kelly grows faster but with deeper swings; flat is steadier. True edge "
                       "in reality = beating the **closing line**, which is the honest test.")

    # --- bet log / track record ---
    with bsub[6]:
        st.caption("Log your placed bets and settle them — the only honest way to learn whether "
                   "the model's picks actually make money.")
        log_df = betlog.load()
        if log_df.empty:
            st.info("No bets logged yet. Use **📌 Recommendations → Add these to my bet log**.")
        else:
            st.markdown("##### Settle your bets (set result = win / loss / void)")
            edited_log = st.data_editor(
                log_df, width="stretch", height=320, key="betlog_editor",
                column_config={"result": st.column_config.SelectboxColumn(
                    "result", options=["pending", "win", "loss", "void"])})
            lc1, lc2 = st.columns(2)
            if lc1.button("💾 Save results"):
                betlog.save(edited_log)
                st.success("Saved.")
            if lc2.button("🗑 Clear log"):
                betlog.save(log_df.iloc[0:0])
                st.rerun()
            perf = betlog.performance()
            if perf.get("settled"):
                p1, p2, p3, p4 = st.columns(4)
                p1.metric("Settled bets", perf["settled"])
                p2.metric("Hit rate", f"{perf['hit_rate']:.0%}")
                p3.metric("Profit", f"${perf['profit']:,.0f}")
                p4.metric("ROI / yield", f"{perf['roi_yield']:+.1%}")
                figb = go.Figure(go.Scatter(y=perf["curve"], mode="lines",
                                            line=dict(color="#2a9d8f")))
                figb.update_layout(height=300, xaxis_title="Settled bet #",
                                   yaxis_title="Bankroll ($)", margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(figb, width="stretch")
            else:
                st.caption("Mark some bets win/loss and save to see ROI.")

    st.divider()
    st.caption("⚠️ For research/education. No model guarantees profit; soccer is high-variance "
               "and the market is hard to beat. Only stake what you can afford to lose, use "
               "fractional Kelly, and track results honestly. 18+. Seek help if gambling stops "
               "being fun (e.g. begambleaware.org).")


# === Team Ratings ===
with tab_ratings:
    st.subheader("Strength ratings")
    elo_df = elo_mod.ratings_frame(predictor.elo)
    elo_df = elo_df[elo_df["team"].isin(teams)].reset_index(drop=True)
    atk = pd.DataFrame({"team": list(predictor.dc.attack),
                        "attack": list(predictor.dc.attack.values()),
                        "defence": [predictor.dc.defence[t] for t in predictor.dc.attack]})
    merged = elo_df.merge(atk, on="team", how="left").dropna(subset=["attack"])

    s1, s2 = st.columns(2)
    s1.caption("**Attack vs Defence** (bubble size = Elo). Top-right = scores a lot & concedes little.")
    fig = px.scatter(merged, x="attack", y="defence", size="elo", color="elo",
                     hover_name="team", text="team", color_continuous_scale="Tealgrn", height=460)
    fig.update_traces(textposition="top center", textfont_size=9)
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title="Attack (→ scores more)", yaxis_title="Defence (↑ concedes less)")
    s1.plotly_chart(fig, width="stretch")

    s2.caption("**Elo distribution** across the 48 qualified teams.")
    fig2 = px.histogram(merged, x="elo", nbins=20, height=460, color_discrete_sequence=["#2a9d8f"])
    fig2.update_layout(margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Teams",
                       xaxis_title="Elo rating")
    s2.plotly_chart(fig2, width="stretch")

    show = merged.sort_values("elo", ascending=False).reset_index(drop=True)
    show["elo"] = show["elo"].round(0)
    show[["attack", "defence"]] = show[["attack", "defence"]].round(3)
    st.dataframe(show, width="stretch", height=420)

# === Observability ===
with tab_obs:
    st.subheader("🔬 System & model observability")
    dm = obs.data_metrics()
    mm = obs.model_metrics()

    st.markdown("##### Data freshness & coverage")
    d1, d2, d3, d4, d5 = st.columns(5)
    d1.metric("Played matches", f"{dm['played_matches']:,}")
    d2.metric("Distinct teams", dm["distinct_teams"])
    d3.metric("Latest result", dm["latest_match"], f"{dm['days_since_last_result']}d ago")
    d4.metric("Data cache age", f"{dm['cache_age_hours']}h" if dm["cache_age_hours"] is not None else "—")
    d5.metric("WC2026 fixtures", dm["wc2026_fixtures"])

    dec_df = pd.DataFrame({"decade": list(dm["matches_by_decade"]),
                           "matches": list(dm["matches_by_decade"].values())})
    figd = px.bar(dec_df, x="decade", y="matches", height=280,
                  color_discrete_sequence=["#264653"])
    figd.update_layout(margin=dict(l=10, r=10, t=10, b=10),
                       xaxis_title="Decade", yaxis_title="Matches in dataset")
    st.plotly_chart(figd, width="stretch")

    st.markdown("##### Model diagnostics")
    if mm.get("fitted"):
        v1, v2, v3, v4, v5 = st.columns(5)
        v1.metric("Teams rated", mm["teams_rated"])
        v2.metric("Home advantage", f"×{mm['home_advantage_goal_mult']}")
        v3.metric("Low-score ρ", mm["rho_low_score_corr"])
        v4.metric("Fitted through", mm["fitted_through"])
        v5.metric("Model age", f"{mm['model_age_hours']}h" if mm["model_age_hours"] is not None else "—")
        v6, v7, v8 = st.columns(3)
        v6.metric("Attack spread (σ)", mm["attack_spread_std"])
        v7.metric("Defence spread (σ)", mm["defence_spread_std"])
        v8.metric("Half-life (days)", int(mm["half_life_days"]))

    st.markdown("##### Prediction health across upcoming fixtures")
    ph = pred_health()
    h1, h2 = st.columns(2)
    figh = px.histogram(ph, x="favourite_prob", nbins=20, height=320,
                        color_discrete_sequence=["#2a9d8f"])
    figh.update_layout(margin=dict(l=10, r=10, t=10, b=10),
                       xaxis_title="Favourite win probability", yaxis_title="Fixtures",
                       xaxis=dict(tickformat=".0%"))
    h1.caption("Higher = more lopsided fixtures; clustering near 0.4 = many tight games.")
    h1.plotly_chart(figh, width="stretch")

    figs = px.scatter(ph, x="draw_prob", y="entropy_bits", hover_name="match",
                      color="favourite_prob", color_continuous_scale="Tealgrn", height=320)
    figs.update_layout(margin=dict(l=10, r=10, t=10, b=10),
                       xaxis_title="Draw probability", yaxis_title="Outcome entropy (bits)",
                       xaxis=dict(tickformat=".0%"))
    h2.caption("Outcome uncertainty per fixture — higher entropy = harder to call.")
    h2.plotly_chart(figs, width="stretch")

    st.markdown("##### Backtest (holdout vs base-rate baseline)")
    if st.button("Run backtest (cutoff 2022-06-01, ~15s)"):
        from wcpredictor.eval import backtest as bt
        with st.spinner("Fitting on pre-cutoff data and scoring the holdout..."):
            res = bt.run(cutoff="2022-06-01")
        c1, c2, c3 = st.columns(3)
        c1.metric("Log-loss", res["model"]["log_loss"],
                  f"{res['model']['log_loss'] - res['baseline_base_rate']['log_loss']:+.3f} vs baseline")
        c2.metric("Brier", res["model"]["brier"],
                  f"{res['model']['brier'] - res['baseline_base_rate']['brier']:+.3f} vs baseline")
        c3.metric("Accuracy", f"{res['model']['accuracy']:.1%}",
                  f"{(res['model']['accuracy'] - res['baseline_base_rate']['accuracy']):+.1%} vs baseline")
        cal = pd.DataFrame(res["calibration"])
        figc = go.Figure()
        figc.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect",
                         line=dict(dash="dash", color="#999"))
        figc.add_scatter(x=cal["predicted"], y=cal["actual"], mode="lines+markers",
                         name="Model", line=dict(color="#e76f51", width=3))
        figc.update_layout(height=380, xaxis_title="Predicted favourite win prob",
                           yaxis_title="Actual win rate", margin=dict(l=10, r=10, t=10, b=10),
                           xaxis=dict(tickformat=".0%"), yaxis=dict(tickformat=".0%"))
        st.plotly_chart(figc, width="stretch")
        st.caption(f"{res['n_matches']:,} out-of-sample matches · exact-score top-1 "
                   f"accuracy {res['exact_score_top1_accuracy']:.1%}")

    st.markdown("##### Multi-model leaderboard & feature importance")
    st.caption("Holdout comparison of all five models + the voting ensembles, and what "
               "drives the ML view. The ensemble should top the table.")
    if st.button("Run multi-model comparison (~30s)"):
        lb = model_leaderboard("2022-06-01")
        board = pd.DataFrame(lb["leaderboard"])
        figlb = px.bar(board.sort_values("log_loss", ascending=False),
                       x="log_loss", y="model", orientation="h",
                       color="log_loss", color_continuous_scale="RdYlGn_r", height=360,
                       text="log_loss")
        figlb.update_layout(margin=dict(l=10, r=10, t=10, b=10),
                            xaxis_title="Log-loss (lower = better)", yaxis_title="")
        st.plotly_chart(figlb, width="stretch")
        st.dataframe(board, width="stretch")

        ens = load_ensemble()
        if ens is not None and ens.ml is not None:
            from wcpredictor.models.ml_models import feature_importance
            fi = feature_importance(ens.ml)
            if not fi.empty:
                figfi = px.bar(fi.sort_values("mean"), x="mean", y="feature",
                               orientation="h", height=420,
                               color_discrete_sequence=["#2a9d8f"])
                figfi.update_layout(margin=dict(l=10, r=10, t=10, b=10),
                                    xaxis_title="Mean tree importance", yaxis_title="")
                st.caption("Which features the tree models lean on most:")
                st.plotly_chart(figfi, width="stretch")
