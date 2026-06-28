"use client";
import { ReactNode } from "react";

export function Card({ title, subtitle, children, className = "" }: {
  title?: ReactNode; subtitle?: ReactNode; children: ReactNode; className?: string;
}) {
  return (
    <div className={`rounded-xl border border-line bg-panel p-4 ${className}`}>
      {title && <div className="mb-1 text-sm font-semibold text-gray-200">{title}</div>}
      {subtitle && <div className="mb-3 text-xs text-muted">{subtitle}</div>}
      {children}
    </div>
  );
}

export function Metric({ label, value, sub, accent }: {
  label: string; value: ReactNode; sub?: ReactNode; accent?: "teal" | "sand" | "coral";
}) {
  const color = accent === "teal" ? "text-teal" : accent === "sand" ? "text-sand"
    : accent === "coral" ? "text-coral" : "text-gray-100";
  return (
    <div className="rounded-lg border border-line bg-panel2 px-3 py-2.5">
      <div className="text-[11px] uppercase tracking-wide text-muted">{label}</div>
      <div className={`mt-0.5 text-xl font-semibold tabular-nums ${color}`}>{value}</div>
      {sub && <div className="mt-0.5 text-[11px] text-muted">{sub}</div>}
    </div>
  );
}

export function Select({ label, value, onChange, options }: {
  label?: string; value: string; onChange: (v: string) => void; options: string[] | { value: string; label: string }[];
}) {
  const opts = options.map((o) => (typeof o === "string" ? { value: o, label: o } : o));
  return (
    <label className="block text-xs text-muted">
      {label && <span className="mb-1 block">{label}</span>}
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="w-full rounded-lg border border-line bg-panel2 px-3 py-2 text-sm text-gray-100 outline-none focus:border-teal"
      >
        {opts.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
      </select>
    </label>
  );
}

export function NumberInput({ label, value, onChange, step = 1, min, max }: {
  label?: string; value: number; onChange: (v: number) => void; step?: number; min?: number; max?: number;
}) {
  return (
    <label className="block text-xs text-muted">
      {label && <span className="mb-1 block">{label}</span>}
      <input
        type="number" value={value} step={step} min={min} max={max}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="w-full rounded-lg border border-line bg-panel2 px-3 py-2 text-sm text-gray-100 outline-none focus:border-teal"
      />
    </label>
  );
}

export function Slider({ label, value, onChange, min, max, step = 1, fmt }: {
  label: string; value: number; onChange: (v: number) => void; min: number; max: number; step?: number;
  fmt?: (v: number) => string;
}) {
  return (
    <label className="block text-xs text-muted">
      <span className="mb-1 flex justify-between">
        <span>{label}</span>
        <span className="text-gray-200 tabular-nums">{fmt ? fmt(value) : value}</span>
      </span>
      <input
        type="range" value={value} min={min} max={max} step={step}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="w-full accent-teal"
      />
    </label>
  );
}

export function Toggle({ label, checked, onChange }: {
  label: string; checked: boolean; onChange: (v: boolean) => void;
}) {
  return (
    <label className="flex cursor-pointer items-center gap-2 text-xs text-gray-300">
      <input
        type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)}
        className="h-4 w-4 rounded border-line bg-panel2 accent-teal"
      />
      {label}
    </label>
  );
}

export function Button({ children, onClick, variant = "primary", disabled, loading }: {
  children: ReactNode; onClick?: () => void; variant?: "primary" | "ghost"; disabled?: boolean; loading?: boolean;
}) {
  const base = "rounded-lg px-4 py-2 text-sm font-medium transition disabled:opacity-50 disabled:cursor-not-allowed";
  const styles = variant === "primary"
    ? "bg-teal text-black hover:bg-teal/90"
    : "border border-line bg-panel2 text-gray-200 hover:border-teal";
  return (
    <button className={`${base} ${styles}`} onClick={onClick} disabled={disabled || loading}>
      {loading ? "Working…" : children}
    </button>
  );
}

export function Pct({ v, d = 0 }: { v: number; d?: number }) {
  return <span className="tabular-nums">{(v * 100).toFixed(d)}%</span>;
}

export function Spinner({ label }: { label?: string }) {
  return (
    <div className="flex items-center gap-3 py-8 text-sm text-muted">
      <span className="h-4 w-4 animate-spin rounded-full border-2 border-line border-t-teal" />
      {label || "Loading…"}
    </div>
  );
}

export function ErrorNote({ msg }: { msg: string }) {
  return <div className="rounded-lg border border-coral/40 bg-coral/10 px-3 py-2 text-xs text-coral">{msg}</div>;
}

export function Info({ children }: { children: ReactNode }) {
  return <div className="rounded-lg border border-line bg-panel2 px-3 py-2 text-xs text-muted">{children}</div>;
}

export function DataTable({ columns, rows, height }: {
  columns: { key: string; label: string; fmt?: (v: any, row: any) => ReactNode }[];
  rows: Record<string, any>[];
  height?: number;
}) {
  return (
    <div className="overflow-auto rounded-lg border border-line" style={height ? { maxHeight: height } : undefined}>
      <table className="data">
        <thead>
          <tr>{columns.map((c) => <th key={c.key}>{c.label}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              {columns.map((c) => <td key={c.key}>{c.fmt ? c.fmt(r[c.key], r) : String(r[c.key] ?? "")}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
