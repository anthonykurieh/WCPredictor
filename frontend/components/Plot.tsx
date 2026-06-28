"use client";
import dynamic from "next/dynamic";

const ReactPlot = dynamic(() => import("./PlotlyClient"), { ssr: false });

// Shared dark theme so every chart matches the analytics look.
export const PLOT_FONT = "#c7d0da";
export const COLORS = {
  teal: "#2a9d8f", sand: "#e9c46a", coral: "#e76f51", ink: "#3a6b7e",
  grid: "#1b232d", line: "#2a3744",
};

// Layout/data are passed through to plotly untyped — the backend already
// validates the data contract, and plotly's strict types fight every call site.
const baseLayout: any = {
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "rgba(0,0,0,0)",
  font: { color: PLOT_FONT, size: 12 },
  margin: { l: 48, r: 16, t: 16, b: 40 },
  xaxis: { gridcolor: COLORS.grid, zerolinecolor: COLORS.line },
  yaxis: { gridcolor: COLORS.grid, zerolinecolor: COLORS.line },
  legend: { orientation: "h", y: 1.12, font: { size: 11 } },
};

export default function Plot({
  data, layout, height = 320,
}: { data: any[]; layout?: any; height?: number }) {
  const merged: any = {
    ...baseLayout,
    ...layout,
    height,
    xaxis: { ...baseLayout.xaxis, ...(layout?.xaxis || {}) },
    yaxis: { ...baseLayout.yaxis, ...(layout?.yaxis || {}) },
  };
  const config: any = { displayModeBar: false, responsive: true };
  return (
    <ReactPlot
      data={data}
      layout={merged}
      config={config}
      style={{ width: "100%", height }}
      useResizeHandler
    />
  );
}
