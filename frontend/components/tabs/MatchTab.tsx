"use client";
import { useCallback, useEffect, useMemo, useState } from "react";
import { api, Health, PredictResp, Vote } from "@/lib/api";
import Plot, { COLORS } from "@/components/Plot";
import ProbBar from "@/components/ProbBar";
import {
  Card, Metric, Select, Toggle, Slider, Button, Spinner, ErrorNote, Info, DataTable, Pct,
} from "@/components/ui";

const DEFAULT_SIGNALS = {
  enabled: false, weather_heat: false, altitude: true, travel: false,
  surface: true, recent_form: true, injuries: false,
  recency_strength: 0.5, recent_window: 5, kickoff_hour: 18,
  city: null as string | null, date: null as string | null,
};

export default function MatchTab({ teams, health }: { teams: string[]; health: Health | null }) {
  const [home, setHome] = useState(teams.includes("Brazil") ? "Brazil" : teams[0]);
  const [away, setAway] = useState(teams.includes("France") ? "France" : teams[1]);
  const [neutral, setNeutral] = useState(true);
  const [sig, setSig] = useState(DEFAULT_SIGNALS);
  const [data, setData] = useState<PredictResp | null>(null);
  const [vote, setVote] = useState<Vote | null>(null);
  const [method, setMethod] = useState("weighted");
  const [err, setErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [preview, setPreview] = useState<string | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);

  const run = useCallback(async () => {
    if (home === away) { setErr("Pick two different teams."); return; }
    setErr(null); setLoading(true);
    try {
      const d = await api.predict({ home, away, neutral, signals: sig });
      setData(d);
      api.ensemble({ home, away, neutral, method }).then(setVote).catch(() => setVote(null));
    } catch (e: any) { setErr(e.message); } finally { setLoading(false); }
  }, [home, away, neutral, sig, method]);

  useEffect(() => { run(); /* eslint-disable-next-line */ }, [home, away, neutral]);
  useEffect(() => { if (data) api.ensemble({ home, away, neutral, method }).then(setVote).catch(() => {}); /* eslint-disable-next-line */ }, [method]);

  const genPreview = async () => {
    setPreviewLoading(true); setPreview(null);
    try { setPreview((await api.preview({ home, away, neutral, signals: sig })).text); }
    catch (e: any) { setPreview(`_${e.message}_`); } finally { setPreviewLoading(false); }
  };

  return (
    <div className="space-y-4">
      {/* selectors */}
      <Card>
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-[1fr_1fr_auto_auto] sm:items-end">
          <Select label="Home / Team A" value={home} onChange={setHome} options={teams} />
          <Select label="Away / Team B" value={away} onChange={setAway} options={teams} />
          <div className="pb-2"><Toggle label="Neutral venue" checked={neutral} onChange={setNeutral} /></div>
          <Button onClick={run} loading={loading}>Predict</Button>
        </div>
        <SignalPanel sig={sig} setSig={setSig} onApply={run} />
      </Card>

      {err && <ErrorNote msg={err} />}
      {loading && !data && <Spinner label="Running model…" />}

      {data && (
        <>
          {data.signals.rows.length > 0 && (
            <Info>
              <b>Signals applied</b> → home xG ×{data.signals.home_mult.toFixed(3)}, away xG ×{data.signals.away_mult.toFixed(3)} ·{" "}
              base <Pct v={data.base_1x2[0]} />/<Pct v={data.base_1x2[1]} />/<Pct v={data.base_1x2[2]} /> →{" "}
              adjusted <Pct v={data.blended_1x2[0]} />/<Pct v={data.blended_1x2[1]} />/<Pct v={data.blended_1x2[2]} />
            </Info>
          )}

          <Card>
            <ProbBar p={data.blended_1x2} home={home} away={away} />
            <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-5">
              <Metric label={`${home} win`} value={<Pct v={data.summary.p_home} d={1} />} accent="teal" />
              <Metric label="Draw" value={<Pct v={data.summary.p_draw} d={1} />} accent="sand" />
              <Metric label={`${away} win`} value={<Pct v={data.summary.p_away} d={1} />} accent="coral" />
              <Metric label="Most likely" value={data.summary.most_likely_score} />
              <Metric label="Total xG" value={(data.summary.exp_home_goals + data.summary.exp_away_goals).toFixed(2)} />
            </div>
          </Card>

          <div className="grid gap-4 lg:grid-cols-2">
            <Card title="Scoreline distribution">
              <Heatmap matrix={data.matrix} home={home} away={away} />
            </Card>
            <Card title="Goal distributions">
              <GoalsCurve eh={data.summary.exp_home_goals} ea={data.summary.exp_away_goals} home={home} away={away} />
            </Card>
            <Card title="Over / Under curve">
              <OverUnder matrix={data.matrix} />
            </Card>
            <Card title="Markets">
              <div className="space-y-1.5 text-sm">
                <div><span className="text-muted">xG</span> — {home}: <b>{data.summary.exp_home_goals}</b> · {away}: <b>{data.summary.exp_away_goals}</b></div>
                <div><span className="text-muted">Over 2.5 goals:</span> <b><Pct v={data.summary["over_2.5"]} /></b> &nbsp;|&nbsp; <span className="text-muted">BTTS:</span> <b><Pct v={data.summary.btts_yes} /></b></div>
              </div>
              <div className="mt-3">
                <DataTable
                  columns={[{ key: "0", label: "Score" }, { key: "1", label: "Prob", fmt: (v) => <Pct v={v} d={1} /> }]}
                  rows={data.summary.top_scores.map(([s, p]) => ({ "0": s, "1": p }))}
                />
              </div>
            </Card>
          </div>

          {/* attribution */}
          <Card title="🔍 Why this prediction? — effect of each data point"
                subtitle="Dixon-Coles is log-linear, so expected goals decompose exactly into additive contributions.">
            <div className="grid gap-4 lg:grid-cols-2">
              <Waterfall comps={data.explain.home.components} title={home} xg={data.explain.home.xg} />
              <Waterfall comps={data.explain.away.components} title={away} xg={data.explain.away.xg} />
            </div>
            <div className="mt-4 grid gap-4 lg:grid-cols-[2fr_3fr]">
              <div>
                <div className="mb-2 text-xs text-muted">Model blend (Dixon-Coles vs Elo)</div>
                <BlendBars blend={data.explain.blend} home={home} away={away} />
                <div className="mt-2 text-xs text-muted">
                  Elo: {home} {data.explain.elo.home_elo} vs {away} {data.explain.elo.away_elo} (gap {data.explain.elo.diff > 0 ? "+" : ""}{data.explain.elo.diff})
                </div>
              </div>
              <div>
                <div className="mb-2 text-xs text-muted">Sensitivity — how P(home win) moves when each lever flips</div>
                <Tornado rows={data.sensitivity} />
              </div>
            </div>
          </Card>

          {/* ensemble */}
          <Card title="🤖 Models & voting — five techniques, one ensemble">
            {!vote ? <Info>ML ensemble unavailable on this backend.</Info> : (
              <>
                <div className="mb-3 flex items-center gap-2 text-xs">
                  <span className="text-muted">Voting:</span>
                  {["weighted", "soft"].map((m) => (
                    <button key={m} onClick={() => setMethod(m)}
                      className={`rounded-md px-2.5 py-1 ${method === m ? "bg-teal text-black" : "bg-panel2 text-gray-300"}`}>
                      {m}
                    </button>
                  ))}
                </div>
                <div className="grid gap-4 lg:grid-cols-[3fr_2fr]">
                  <MembersChart vote={vote} home={home} away={away} />
                  <div className="space-y-2">
                    <div className="grid grid-cols-3 gap-2">
                      <Metric label={`Ens — ${home}`} value={<Pct v={vote.ensemble[0]} d={1} />} accent="teal" />
                      <Metric label="Ens — Draw" value={<Pct v={vote.ensemble[1]} d={1} />} accent="sand" />
                      <Metric label={`Ens — ${away}`} value={<Pct v={vote.ensemble[2]} d={1} />} accent="coral" />
                    </div>
                    <Info>
                      Hard-vote tally: {home} {vote.hard_votes.home} · Draw {vote.hard_votes.draw} · {away} {vote.hard_votes.away} → agreement <Pct v={vote.agreement} />
                    </Info>
                    <WeightBars weights={vote.weights} />
                  </div>
                </div>
              </>
            )}
          </Card>

          {/* AI preview */}
          <Card title="📝 AI match preview" subtitle="Manager tactics, players, injuries — grounded in the model numbers.">
            <Button variant="ghost" onClick={genPreview} loading={previewLoading} disabled={!health?.llm}>
              {health?.llm ? "Generate AI match preview" : "Set ANTHROPIC_API_KEY on backend to enable"}
            </Button>
            {preview && <div className="mt-3 whitespace-pre-wrap rounded-lg border border-line bg-panel2 p-3 text-sm leading-relaxed text-gray-200">{preview}</div>}
          </Card>
        </>
      )}
    </div>
  );
}

function SignalPanel({ sig, setSig, onApply }: { sig: typeof DEFAULT_SIGNALS; setSig: (s: any) => void; onApply: () => void }) {
  const [open, setOpen] = useState(false);
  const upd = (k: string, v: any) => setSig({ ...sig, [k]: v });
  return (
    <div className="mt-3 rounded-lg border border-line bg-panel2/50">
      <button onClick={() => setOpen(!open)} className="flex w-full items-center justify-between px-3 py-2 text-xs text-gray-300">
        <span>⚙️ Data signals — venue, weather, altitude, travel, surface, recent form</span>
        <span>{open ? "▲" : "▼"}</span>
      </button>
      {open && (
        <div className="space-y-3 border-t border-line px-3 py-3">
          <Toggle label="Enable signal adjustments" checked={sig.enabled} onChange={(v) => upd("enabled", v)} />
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
            <Toggle label="Weather / heat" checked={sig.weather_heat} onChange={(v) => upd("weather_heat", v)} />
            <Toggle label="Altitude" checked={sig.altitude} onChange={(v) => upd("altitude", v)} />
            <Toggle label="Travel fatigue" checked={sig.travel} onChange={(v) => upd("travel", v)} />
            <Toggle label="Pitch surface" checked={sig.surface} onChange={(v) => upd("surface", v)} />
            <Toggle label="Recent form" checked={sig.recent_form} onChange={(v) => upd("recent_form", v)} />
            <Toggle label="Injuries (API key)" checked={sig.injuries} onChange={(v) => upd("injuries", v)} />
          </div>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <Slider label="Recency emphasis" value={sig.recency_strength} min={0} max={1} step={0.05} onChange={(v) => upd("recency_strength", v)} fmt={(v) => v.toFixed(2)} />
            <Slider label="Recent-form window" value={sig.recent_window} min={3} max={10} onChange={(v) => upd("recent_window", v)} />
            <Slider label="Kick-off hour" value={sig.kickoff_hour} min={11} max={22} onChange={(v) => upd("kickoff_hour", v)} fmt={(v) => `${v}:00`} />
          </div>
          <Button variant="ghost" onClick={onApply}>Apply signals</Button>
        </div>
      )}
    </div>
  );
}

// --- charts --------------------------------------------------------------
function Heatmap({ matrix, home, away }: { matrix: number[][]; home: string; away: string }) {
  const top = 6;
  const z = matrix.slice(0, top + 1).map((r) => r.slice(0, top + 1));
  const labels = Array.from({ length: top + 1 }, (_, i) => String(i));
  return (
    <Plot height={360}
      data={[{ z, x: labels, y: labels, type: "heatmap", colorscale: "Tealgrn",
        hovertemplate: `${home} %{y}-%{x} ${away}<br>%{z:.1%}<extra></extra>`, colorbar: { title: "P" } as any }]}
      layout={{ xaxis: { title: `${away} goals` }, yaxis: { title: `${home} goals` }, margin: { l: 50, r: 10, t: 10, b: 40 } }}
    />
  );
}

function poissonPmf(k: number, lam: number) {
  let f = 1; for (let i = 2; i <= k; i++) f *= i;
  return (Math.exp(-lam) * Math.pow(lam, k)) / f;
}
function GoalsCurve({ eh, ea, home, away }: { eh: number; ea: number; home: string; away: string }) {
  const ks = Array.from({ length: 8 }, (_, i) => i);
  return (
    <Plot height={300}
      data={[
        { x: ks, y: ks.map((k) => poissonPmf(k, eh)), type: "bar", name: home, marker: { color: COLORS.teal, opacity: 0.8 } },
        { x: ks, y: ks.map((k) => poissonPmf(k, ea)), type: "bar", name: away, marker: { color: COLORS.coral, opacity: 0.8 } },
      ]}
      layout={{ barmode: "group", xaxis: { title: "Goals scored" }, yaxis: { title: "Probability" } }}
    />
  );
}

function OverUnder({ matrix }: { matrix: number[][] }) {
  const lines: number[] = []; for (let L = 0.5; L < 6.6; L += 1) lines.push(L);
  const over = lines.map((L) => {
    let s = 0; matrix.forEach((row, i) => row.forEach((v, j) => { if (i + j > L) s += v; }));
    return s;
  });
  return (
    <Plot height={300}
      data={[{ x: lines, y: over, type: "scatter", mode: "lines+markers", fill: "tozeroy",
        line: { color: COLORS.ink, width: 3 }, fillcolor: "rgba(58,107,126,0.15)" }]}
      layout={{ xaxis: { title: "Total goals line" }, yaxis: { title: "P(over)", tickformat: ".0%", range: [0, 1] } }}
    />
  );
}

function Waterfall({ comps, title, xg }: { comps: { name: string; log_effect: number; multiplier: number }[]; title: string; xg: number }) {
  return (
    <div>
      <div className="mb-1 text-xs text-muted">{title} — xG = {xg.toFixed(2)} (log-goal contributions)</div>
      <Plot height={320}
        data={[{
          type: "waterfall", orientation: "v", measure: comps.map(() => "relative"),
          x: comps.map((c) => c.name), y: comps.map((c) => c.log_effect),
          text: comps.map((c) => `×${c.multiplier.toFixed(2)}`), textposition: "outside",
          connector: { line: { color: "#555" } },
          decreasing: { marker: { color: COLORS.coral } }, increasing: { marker: { color: COLORS.teal } },
        } as any]}
        layout={{ margin: { l: 40, r: 10, t: 10, b: 90 }, yaxis: { title: "log(goals)" }, xaxis: { tickangle: -30 } }}
      />
    </div>
  );
}

function BlendBars({ blend, home, away }: { blend: any; home: string; away: string }) {
  const sources = [`Dixon-Coles (${(blend.dc_weight * 100).toFixed(0)}%)`, `Elo (${(blend.elo_weight * 100).toFixed(0)}%)`, "Blended"];
  const rows = [blend.dc_1x2, blend.elo_1x2, blend.blended_1x2];
  return (
    <Plot height={300}
      data={[
        { x: sources, y: rows.map((r) => r[0]), type: "bar", name: home, marker: { color: COLORS.teal } },
        { x: sources, y: rows.map((r) => r[1]), type: "bar", name: "Draw", marker: { color: COLORS.sand } },
        { x: sources, y: rows.map((r) => r[2]), type: "bar", name: away, marker: { color: COLORS.coral } },
      ]}
      layout={{ barmode: "group", yaxis: { tickformat: ".0%" } }}
    />
  );
}

function Tornado({ rows }: { rows: { factor: string; delta: number }[] }) {
  const r = rows.filter((x) => x.factor !== "Full model").sort((a, b) => Math.abs(a.delta) - Math.abs(b.delta));
  return (
    <Plot height={320}
      data={[{ x: r.map((x) => x.delta), y: r.map((x) => x.factor), type: "bar", orientation: "h",
        marker: { color: r.map((x) => (x.delta >= 0 ? COLORS.teal : COLORS.coral)) },
        text: r.map((x) => `${x.delta >= 0 ? "+" : ""}${(x.delta * 100).toFixed(1)}%`), textposition: "outside" }]}
      layout={{ xaxis: { title: "Δ P(home win)", tickformat: "+.0%" }, margin: { l: 200, r: 30, t: 10, b: 40 } }}
    />
  );
}

function MembersChart({ vote, home, away }: { vote: Vote; home: string; away: string }) {
  const names = [...Object.keys(vote.members), "⭐ Ensemble"];
  const getRow = (n: string) => (n === "⭐ Ensemble" ? vote.ensemble : vote.members[n]);
  return (
    <Plot height={340}
      data={[
        { x: names, y: names.map((n) => getRow(n)[0]), type: "bar", name: home, marker: { color: COLORS.teal } },
        { x: names, y: names.map((n) => getRow(n)[1]), type: "bar", name: "Draw", marker: { color: COLORS.sand } },
        { x: names, y: names.map((n) => getRow(n)[2]), type: "bar", name: away, marker: { color: COLORS.coral } },
      ]}
      layout={{ barmode: "group", yaxis: { tickformat: ".0%" }, xaxis: { tickangle: -20 } }}
    />
  );
}

function WeightBars({ weights }: { weights: Record<string, number> }) {
  const entries = Object.entries(weights).sort((a, b) => a[1] - b[1]);
  return (
    <div>
      <div className="mb-1 text-xs text-muted">Voting weights (∝ 1 / backtest log-loss)</div>
      <Plot height={200}
        data={[{ x: entries.map((e) => e[1]), y: entries.map((e) => e[0]), type: "bar", orientation: "h", marker: { color: COLORS.ink } }]}
        layout={{ margin: { l: 130, r: 10, t: 6, b: 30 }, xaxis: { title: "weight" } }}
      />
    </div>
  );
}
