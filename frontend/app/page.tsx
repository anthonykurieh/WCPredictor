"use client";
import { useEffect, useState } from "react";
import { api, Health } from "@/lib/api";
import { Spinner, ErrorNote } from "@/components/ui";
import MatchTab from "@/components/tabs/MatchTab";
import BettingTab from "@/components/tabs/BettingTab";
import FixturesTab from "@/components/tabs/FixturesTab";
import SimTab from "@/components/tabs/SimTab";
import AdvancedTab from "@/components/tabs/AdvancedTab";
import RatingsTab from "@/components/tabs/RatingsTab";
import ObservabilityTab from "@/components/tabs/ObservabilityTab";

const TABS = [
  { id: "match", label: "🎯 Match Predictor" },
  { id: "betting", label: "💰 Betting" },
  { id: "fixtures", label: "📅 Fixtures" },
  { id: "sim", label: "🏆 Tournament Sim" },
  { id: "advanced", label: "📈 Advanced" },
  { id: "ratings", label: "📊 Team Ratings" },
  { id: "obs", label: "🔬 Observability" },
];

export default function Page() {
  const [teams, setTeams] = useState<string[] | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [tab, setTab] = useState("match");

  useEffect(() => {
    api.teams().then((r) => setTeams(r.teams)).catch((e) => setErr(e.message));
    api.health().then(setHealth).catch(() => {});
  }, []);

  return (
    <div className="mx-auto max-w-7xl px-4 pb-24 pt-6">
      <header className="mb-5">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <h1 className="text-2xl font-bold tracking-tight">
              ⚽ World Cup 2026 — Match &amp; Tournament Predictor
            </h1>
            <p className="mt-1 text-sm text-muted">
              Dixon-Coles · Elo · ML ensemble · Monte-Carlo sim · betting value · StatsBomb analytics.
            </p>
          </div>
          {health && (
            <div className="flex gap-2 text-[11px]">
              <Badge ok={health.model_loaded} label="Model" />
              <Badge ok={health.llm} label="AI previews" />
              <Badge ok={health.odds_api} label="Live odds" />
            </div>
          )}
        </div>
      </header>

      <nav className="mb-6 flex flex-wrap gap-1.5 border-b border-line pb-2">
        {TABS.map((t) => (
          <button
            key={t.id}
            onClick={() => setTab(t.id)}
            className={`rounded-lg px-3 py-1.5 text-sm transition ${
              tab === t.id ? "bg-teal text-black font-medium" : "text-gray-300 hover:bg-panel2"
            }`}
          >
            {t.label}
          </button>
        ))}
      </nav>

      {err && <ErrorNote msg={`Cannot reach the API (${err}). Is the backend running on ${process.env.NEXT_PUBLIC_API_BASE || "http://localhost:8000"}?`} />}
      {!teams && !err && <Spinner label="Connecting to model API…" />}

      {teams && (
        <main>
          {tab === "match" && <MatchTab teams={teams} health={health} />}
          {tab === "betting" && <BettingTab teams={teams} health={health} />}
          {tab === "fixtures" && <FixturesTab />}
          {tab === "sim" && <SimTab />}
          {tab === "advanced" && <AdvancedTab />}
          {tab === "ratings" && <RatingsTab />}
          {tab === "obs" && <ObservabilityTab />}
        </main>
      )}
    </div>
  );
}

function Badge({ ok, label }: { ok: boolean; label: string }) {
  return (
    <span className={`rounded-full border px-2 py-0.5 ${
      ok ? "border-teal/40 bg-teal/10 text-teal" : "border-line bg-panel2 text-muted"
    }`}>
      {ok ? "●" : "○"} {label}
    </span>
  );
}
