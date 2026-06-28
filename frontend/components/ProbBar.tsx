"use client";
import Plot, { COLORS } from "./Plot";
import type { Triple } from "@/lib/api";

// Stacked horizontal 1X2 bar — the signature header chart.
export default function ProbBar({ p, home, away, height = 96 }: {
  p: Triple; home: string; away: string; height?: number;
}) {
  const [h, d, a] = p;
  const seg = (x: number, name: string, color: string) => ({
    x: [x], y: ["1X2"], orientation: "h" as const, type: "bar" as const, name,
    marker: { color }, text: [`${(x * 100).toFixed(0)}%`], textposition: "inside" as const,
    insidetextanchor: "middle" as const, hovertemplate: `${name}: %{x:.1%}<extra></extra>`,
  });
  return (
    <Plot
      height={height}
      data={[seg(h, home, COLORS.teal), seg(d, "Draw", COLORS.sand), seg(a, away, COLORS.coral)]}
      layout={{
        barmode: "stack", showlegend: true,
        margin: { l: 8, r: 8, t: 8, b: 8 },
        xaxis: { range: [0, 1], tickformat: ".0%", showgrid: false },
        yaxis: { showticklabels: false },
        legend: { orientation: "h", y: -0.3, x: 0.5, xanchor: "center" },
      }}
    />
  );
}
