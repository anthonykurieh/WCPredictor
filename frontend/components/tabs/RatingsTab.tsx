"use client";
import { useEffect, useState } from "react";
import { api, RatingRow } from "@/lib/api";
import Plot, { COLORS } from "@/components/Plot";
import { Card, Spinner, ErrorNote, DataTable } from "@/components/ui";

export default function RatingsTab() {
  const [rows, setRows] = useState<RatingRow[] | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => { api.ratings().then((r) => setRows(r.rows)).catch((e) => setErr(e.message)); }, []);

  if (err) return <ErrorNote msg={err} />;
  if (!rows) return <Spinner label="Loading strength ratings…" />;

  return (
    <div className="space-y-4">
      <div className="grid gap-4 lg:grid-cols-2">
        <Card title="Attack vs Defence" subtitle="Bubble size = Elo. Top-right = scores a lot & concedes little.">
          <Plot height={460}
            data={[{
              x: rows.map((r) => r.attack), y: rows.map((r) => r.defence), type: "scatter", mode: "markers+text",
              text: rows.map((r) => r.team), textposition: "top center", textfont: { size: 8 },
              marker: { size: rows.map((r) => 6 + (r.elo - 1400) / 60), color: rows.map((r) => r.elo),
                colorscale: "Tealgrn", showscale: true, colorbar: { title: "Elo" } as any },
              hovertemplate: "%{text}<br>attack %{x:.2f} · defence %{y:.2f}<extra></extra>",
            } as any]}
            layout={{ xaxis: { title: "Attack (→ scores more)" }, yaxis: { title: "Defence (↑ concedes less)" } }}
          />
        </Card>
        <Card title="Elo distribution" subtitle="Across the 48 qualified teams.">
          <Plot height={460}
            data={[{ x: rows.map((r) => r.elo), type: "histogram", nbinsx: 20, marker: { color: COLORS.teal } }]}
            layout={{ xaxis: { title: "Elo rating" }, yaxis: { title: "Teams" } }}
          />
        </Card>
      </div>
      <Card title="Ratings table">
        <DataTable
          height={460}
          columns={[
            { key: "team", label: "Team" },
            { key: "elo", label: "Elo", fmt: (v) => Math.round(v) },
            { key: "attack", label: "Attack", fmt: (v) => v.toFixed(3) },
            { key: "defence", label: "Defence", fmt: (v) => v.toFixed(3) },
          ]}
          rows={rows}
        />
      </Card>
    </div>
  );
}
