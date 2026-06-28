"use client";
import { useEffect, useState } from "react";
import { api } from "@/lib/api";
import Plot, { COLORS } from "@/components/Plot";
import { Card, Metric, Button, Spinner, ErrorNote, DataTable, Pct, Info } from "@/components/ui";

export default function ObservabilityTab() {
  const [obs, setObs] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const [bt, setBt] = useState<any>(null);
  const [btLoading, setBtLoading] = useState(false);
  const [lb, setLb] = useState<any>(null);
  const [lbLoading, setLbLoading] = useState(false);

  useEffect(() => { api.observability().then(setObs).catch((e) => setErr(e.message)); }, []);

  if (err) return <ErrorNote msg={err} />;
  if (!obs) return <Spinner label="Gathering telemetry…" />;
  const { data: dm, model: mm, prediction_health: ph } = obs;
  const decades = Object.entries(dm.matches_by_decade || {});

  return (
    <div className="space-y-4">
      <Card title="Data freshness & coverage">
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
          <Metric label="Played matches" value={dm.played_matches?.toLocaleString()} />
          <Metric label="Distinct teams" value={dm.distinct_teams} />
          <Metric label="Latest result" value={dm.latest_match} sub={`${dm.days_since_last_result}d ago`} />
          <Metric label="Cache age" value={dm.cache_age_hours != null ? `${dm.cache_age_hours}h` : "—"} />
          <Metric label="WC2026 fixtures" value={dm.wc2026_fixtures} />
        </div>
        <div className="mt-3">
          <Plot height={280}
            data={[{ x: decades.map((d) => d[0]), y: decades.map((d) => d[1] as number), type: "bar", marker: { color: COLORS.ink } }]}
            layout={{ xaxis: { title: "Decade" }, yaxis: { title: "Matches" } }}
          />
        </div>
      </Card>

      {mm.fitted && (
        <Card title="Model diagnostics">
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            <Metric label="Teams rated" value={mm.teams_rated} />
            <Metric label="Home advantage" value={`×${mm.home_advantage_goal_mult}`} />
            <Metric label="Low-score ρ" value={mm.rho_low_score_corr} />
            <Metric label="Fitted through" value={mm.fitted_through} />
            <Metric label="Attack σ" value={mm.attack_spread_std} />
            <Metric label="Defence σ" value={mm.defence_spread_std} />
            <Metric label="Half-life (days)" value={mm.half_life_days} />
            <Metric label="Model age" value={mm.model_age_hours != null ? `${mm.model_age_hours}h` : "—"} />
          </div>
        </Card>
      )}

      <div className="grid gap-4 lg:grid-cols-2">
        <Card title="Favourite win probability" subtitle="Clustering near 0.4 = many tight games.">
          <Plot height={320}
            data={[{ x: ph.map((r: any) => r.favourite_prob), type: "histogram", nbinsx: 20, marker: { color: COLORS.teal } }]}
            layout={{ xaxis: { title: "Favourite win prob", tickformat: ".0%" }, yaxis: { title: "Fixtures" } }}
          />
        </Card>
        <Card title="Outcome uncertainty per fixture" subtitle="Higher entropy = harder to call.">
          <Plot height={320}
            data={[{ x: ph.map((r: any) => r.draw_prob), y: ph.map((r: any) => r.entropy_bits),
              text: ph.map((r: any) => r.match), type: "scatter", mode: "markers",
              marker: { color: ph.map((r: any) => r.favourite_prob), colorscale: "Tealgrn", size: 9 },
              hovertemplate: "%{text}<br>draw %{x:.0%} · entropy %{y:.2f}<extra></extra>" } as any]}
            layout={{ xaxis: { title: "Draw probability", tickformat: ".0%" }, yaxis: { title: "Entropy (bits)" } }}
          />
        </Card>
      </div>

      <Card title="Backtest (holdout vs base-rate baseline)" subtitle="Fits on pre-2022-06-01 data and scores the holdout.">
        <Button variant="ghost" onClick={async () => { setBtLoading(true); try { setBt(await api.backtest()); } catch (e: any) { setErr(e.message); } finally { setBtLoading(false); } }} loading={btLoading}>
          Run backtest (~15s)
        </Button>
        {bt && (
          <div className="mt-3 space-y-3">
            <div className="grid grid-cols-3 gap-2">
              <Metric label="Log-loss" value={bt.model.log_loss} sub={`${(bt.model.log_loss - bt.baseline_base_rate.log_loss >= 0 ? "+" : "")}${(bt.model.log_loss - bt.baseline_base_rate.log_loss).toFixed(3)} vs base`} />
              <Metric label="Brier" value={bt.model.brier} sub={`${(bt.model.brier - bt.baseline_base_rate.brier).toFixed(3)} vs base`} />
              <Metric label="Accuracy" value={<Pct v={bt.model.accuracy} d={1} />} />
            </div>
            <Plot height={360}
              data={[
                { x: [0, 1], y: [0, 1], type: "scatter", mode: "lines", name: "Perfect", line: { dash: "dash", color: "#777" } },
                { x: bt.calibration.map((c: any) => c.predicted), y: bt.calibration.map((c: any) => c.actual), type: "scatter", mode: "lines+markers", name: "Model", line: { color: COLORS.coral, width: 3 } },
              ]}
              layout={{ xaxis: { title: "Predicted favourite win prob", tickformat: ".0%" }, yaxis: { title: "Actual win rate", tickformat: ".0%" } }}
            />
            <Info>{bt.n_matches?.toLocaleString()} out-of-sample matches · exact-score top-1 accuracy {(bt.exact_score_top1_accuracy * 100).toFixed(1)}%</Info>
          </div>
        )}
      </Card>

      <Card title="Multi-model leaderboard & feature importance" subtitle="Holdout comparison of all five models + voting ensembles.">
        <Button variant="ghost" onClick={async () => { setLbLoading(true); try { setLb(await api.leaderboard()); } catch (e: any) { setErr(e.message); } finally { setLbLoading(false); } }} loading={lbLoading}>
          Run multi-model comparison (~30s)
        </Button>
        {lb && (
          <div className="mt-3 space-y-3">
            <Plot height={360}
              data={[{ x: [...lb.leaderboard].sort((a: any, b: any) => b.log_loss - a.log_loss).map((r: any) => r.log_loss),
                y: [...lb.leaderboard].sort((a: any, b: any) => b.log_loss - a.log_loss).map((r: any) => r.model),
                type: "bar", orientation: "h", marker: { color: COLORS.teal }, text: [...lb.leaderboard].sort((a: any, b: any) => b.log_loss - a.log_loss).map((r: any) => r.log_loss), textposition: "outside" }]}
              layout={{ xaxis: { title: "Log-loss (lower = better)" }, margin: { l: 150, r: 30, t: 10, b: 40 } }}
            />
            {lb.feature_importance?.length > 0 && (
              <Plot height={420}
                data={[{ x: [...lb.feature_importance].sort((a: any, b: any) => a.mean - b.mean).map((r: any) => r.mean),
                  y: [...lb.feature_importance].sort((a: any, b: any) => a.mean - b.mean).map((r: any) => r.feature),
                  type: "bar", orientation: "h", marker: { color: COLORS.teal } }]}
                layout={{ xaxis: { title: "Mean tree importance" }, margin: { l: 150, r: 10, t: 10, b: 40 } }}
              />
            )}
          </div>
        )}
      </Card>
    </div>
  );
}
