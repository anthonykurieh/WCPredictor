"use client";
import { useState } from "react";
import { api, SimResp } from "@/lib/api";
import Plot, { COLORS } from "@/components/Plot";
import { Card, Metric, Button, Select, Spinner, ErrorNote, DataTable, Pct, Info } from "@/components/ui";

const ROUND_COLS = ["p_R32", "p_R16", "p_QF", "p_SF", "p_final", "p_winner"];
const ROUND_LABELS = ["R32", "R16", "QF", "SF", "Final", "Winner"];

export default function SimTab() {
  const [iters, setIters] = useState("10000");
  const [data, setData] = useState<SimResp | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [abl, setAbl] = useState<{ rows: any[]; columns: string[] } | null>(null);
  const [ablLoading, setAblLoading] = useState(false);

  const run = async () => {
    setLoading(true); setErr(null);
    try { setData(await api.sim(parseInt(iters))); }
    catch (e: any) { setErr(e.message); } finally { setLoading(false); }
  };
  const runAbl = async () => {
    setAblLoading(true);
    try { setAbl(await api.ablation(3000)); } catch (e: any) { setErr(e.message); } finally { setAblLoading(false); }
  };

  return (
    <div className="space-y-4">
      <Card>
        <div className="flex flex-wrap items-end gap-3">
          <div className="w-40"><Select label="Iterations" value={iters} onChange={setIters}
            options={["2000", "5000", "10000", "20000", "50000"]} /></div>
          <Button onClick={run} loading={loading}>Run simulation</Button>
          <span className="pb-2 text-xs text-muted">Samples scorelines from the Dixon-Coles distribution across the full 48-team bracket.</span>
        </div>
      </Card>

      {err && <ErrorNote msg={err} />}
      {loading && <Spinner label="Simulating the tournament…" />}

      {data && (
        <>
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            <Metric label="Favourite" value={data.summary.favourite} sub={<Pct v={data.summary.favourite_prob} d={1} />} accent="teal" />
            <Metric label="Effective contenders" value={data.summary.effective_contenders} />
            <Metric label="Top-5 prob mass" value={<Pct v={data.summary.probability_mass_top5} />} />
            <Metric label="Field uncertainty" value={<Pct v={data.summary.entropy_ratio} />} />
          </div>

          <Card title="Title probability (top 20)">
            <Plot height={560}
              data={[{ x: data.rows.slice(0, 20).map((r) => r.p_winner), y: data.rows.slice(0, 20).map((r) => r.team),
                type: "bar", orientation: "h", marker: { color: COLORS.ink },
                text: data.rows.slice(0, 20).map((r) => `${(r.p_winner * 100).toFixed(1)}%`), textposition: "outside" }]}
              layout={{ yaxis: { autorange: "reversed" }, xaxis: { title: "Win probability", tickformat: ".0%" }, margin: { l: 110, r: 30, t: 10, b: 40 } }}
            />
          </Card>

          <div className="grid gap-4 lg:grid-cols-2">
            <Card title="Run progression (reach each round)">
              <Plot height={460}
                data={[{
                  z: data.rows.slice(0, 12).map((r) => ROUND_COLS.map((c) => (r as any)[c])),
                  x: ROUND_LABELS, y: data.rows.slice(0, 12).map((r) => r.team),
                  type: "heatmap", colorscale: "Viridis",
                  text: data.rows.slice(0, 12).map((r) => ROUND_COLS.map((c) => `${((r as any)[c] * 100).toFixed(0)}%`)) as any,
                  texttemplate: "%{text}", hovertemplate: "%{y} reaches %{x}: %{z:.1%}<extra></extra>",
                } as any]}
                layout={{ yaxis: { autorange: "reversed" }, margin: { l: 110, r: 10, t: 10, b: 30 } }}
              />
            </Card>
            <Card title="Monte-Carlo convergence" subtitle="95% CI on each win probability — wider = noisier.">
              <Plot height={460}
                data={[{
                  x: data.convergence.slice(0, 15).map((c) => c.p_winner),
                  y: data.convergence.slice(0, 15).map((c) => c.team),
                  type: "scatter", mode: "markers", marker: { size: 9, color: COLORS.ink },
                  error_x: { type: "data", symmetric: false,
                    array: data.convergence.slice(0, 15).map((c) => c.ci_high - c.p_winner),
                    arrayminus: data.convergence.slice(0, 15).map((c) => c.p_winner - c.ci_low), color: COLORS.coral } as any,
                } as any]}
                layout={{ yaxis: { autorange: "reversed" }, xaxis: { title: "Win probability (95% CI)", tickformat: ".1%" }, margin: { l: 110, r: 20, t: 10, b: 40 } }}
              />
            </Card>
          </div>

          <Card title="🧪 Ablation — effect of each data point on title odds"
                subtitle="Each variant removes one information source from the goals model and re-runs the tournament.">
            <Button variant="ghost" onClick={runAbl} loading={ablLoading}>Run ablation study (~15s)</Button>
            {abl && (
              <div className="mt-3">
                <Plot height={460}
                  data={abl.columns.slice(1).map((col, i) => ({
                    x: abl.rows.map((r) => r.team), y: abl.rows.map((r) => r[col]), type: "bar", name: col,
                    marker: { color: [COLORS.ink, COLORS.teal, COLORS.sand, COLORS.coral, "#9b5de5"][i % 5] },
                  })) as any}
                  layout={{ barmode: "group", yaxis: { tickformat: ".1%" }, xaxis: { tickangle: -30 }, margin: { l: 50, r: 10, t: 10, b: 90 } }}
                />
              </div>
            )}
          </Card>

          <Card title="Full simulation table">
            <DataTable
              height={400}
              columns={[{ key: "team", label: "Team" },
                ...ROUND_COLS.map((c, i) => ({ key: c, label: ROUND_LABELS[i], fmt: (v: number) => <Pct v={v} d={1} /> }))]}
              rows={data.rows}
            />
          </Card>
        </>
      )}

      {!data && !loading && <Info>Press “Run simulation” to Monte-Carlo the World Cup.</Info>}
    </div>
  );
}
