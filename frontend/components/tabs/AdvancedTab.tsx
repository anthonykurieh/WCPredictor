"use client";
import { useEffect, useMemo, useState } from "react";
import { api, imgUrl } from "@/lib/api";
import { Card, Metric, Select, Spinner, ErrorNote, DataTable, Info } from "@/components/ui";

const YEARS = ["2022", "2018"];
const SUBTABS = [
  { id: "team", label: "🛡 Team profiles" },
  { id: "match", label: "⚽ Match analysis" },
  { id: "player", label: "👤 Player radars" },
];

function PitchImg({ src, alt }: { src: string; alt: string }) {
  const [err, setErr] = useState(false);
  if (err) return <Info>Image unavailable: {alt}</Info>;
  // eslint-disable-next-line @next/next/no-img-element
  return <img src={src} alt={alt} onError={() => setErr(true)}
    className="w-full rounded-lg border border-line bg-[#0e1117]" />;
}

export default function AdvancedTab() {
  const [year, setYear] = useState("2022");
  const [sub, setSub] = useState("team");
  const [available, setAvailable] = useState<boolean | null>(null);
  const [teams, setTeams] = useState<any[]>([]);
  const [players, setPlayers] = useState<any[]>([]);
  const [matches, setMatches] = useState<any[]>([]);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    setAvailable(null); setErr(null);
    api.advancedAvailable(parseInt(year)).then((r) => {
      setAvailable(r.available);
      if (r.available) {
        api.advancedTeams(parseInt(year)).then((d) => setTeams(d.rows)).catch(() => {});
        api.advancedPlayers(parseInt(year)).then((d) => setPlayers(d.rows)).catch(() => {});
        api.advancedMatches(parseInt(year)).then((d) => setMatches(d.rows)).catch(() => {});
      }
    }).catch((e) => { setErr(e.message); setAvailable(false); });
  }, [year]);

  return (
    <div className="space-y-4">
      <Card title="📈 Advanced football metrics — from StatsBomb event data"
            subtitle="xG · npxG · PPDA (pressing) · field tilt · progressive passes · shot maps · pass networks · player radars.">
        <div className="flex flex-wrap items-end gap-3">
          <div className="w-32"><Select label="World Cup" value={year} onChange={setYear} options={YEARS} /></div>
          <div className="flex gap-1.5 pb-0.5">
            {SUBTABS.map((s) => (
              <button key={s.id} onClick={() => setSub(s.id)}
                className={`rounded-lg px-3 py-1.5 text-sm ${sub === s.id ? "bg-teal text-black" : "bg-panel2 text-gray-300"}`}>
                {s.label}
              </button>
            ))}
          </div>
        </div>
      </Card>

      {err && <ErrorNote msg={err} />}
      {available === null && <Spinner label="Checking StatsBomb tables…" />}
      {available === false && (
        <Info>
          Advanced StatsBomb metrics for {year} aren’t built on this backend. Run{" "}
          <code className="text-teal">python -m wcpredictor.pipeline advanced {year}</code> where the API is hosted (fetches ~64 event files once).
        </Info>
      )}

      {available && sub === "team" && <TeamProfiles year={year} teams={teams} />}
      {available && sub === "match" && <MatchAnalysis year={year} matches={matches} />}
      {available && sub === "player" && <PlayerRadars year={year} players={players} />}
    </div>
  );
}

function TeamProfiles({ year, teams }: { year: string; teams: any[] }) {
  const [team, setTeam] = useState<string>("");
  useEffect(() => { if (teams.length && !team) setTeam(teams[0].team); }, [teams]);
  if (!teams.length) return <Spinner />;
  const row = teams.find((t) => t.team === team) || teams[0];
  return (
    <div className="space-y-4">
      <Card>
        <div className="w-64"><Select label="Team" value={team} onChange={setTeam} options={teams.map((t) => t.team)} /></div>
        <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-5">
          <Metric label="xG / match" value={row.xg?.toFixed(2)} accent="teal" />
          <Metric label="xGA / match" value={row.xga?.toFixed(2)} accent="coral" />
          <Metric label="Possession" value={`${row.possession?.toFixed(0)}%`} />
          <Metric label="PPDA (press)" value={row.ppda?.toFixed(1)} />
          <Metric label="Field tilt" value={`${row.field_tilt?.toFixed(0)}%`} />
        </div>
      </Card>
      <div className="grid gap-4 lg:grid-cols-2">
        <Card title="Style percentiles vs the field">
          <PitchImg src={imgUrl(`/api/advanced/team/pizza.png?team=${encodeURIComponent(team)}&year=${year}`)} alt="team pizza" />
        </Card>
        <Card title="xG vs xGA — attack vs defence">
          <PitchImg src={imgUrl(`/api/advanced/scatter.png?year=${year}`)} alt="xg scatter" />
        </Card>
      </div>
      <Card title="Full team metric table">
        <DataTable height={360}
          columns={Object.keys(teams[0]).map((k) => ({ key: k, label: k, fmt: (v: any) => typeof v === "number" ? (Number.isInteger(v) ? v : v.toFixed(2)) : v }))}
          rows={teams} />
      </Card>
    </div>
  );
}

function MatchAnalysis({ year, matches }: { year: string; matches: any[] }) {
  const [mid, setMid] = useState<string>("");
  const [side, setSide] = useState<string>("");
  const [metrics, setMetrics] = useState<any>(null);
  const labelOf = (m: any) => `${m.home_team} ${m.home_score}–${m.away_score} ${m.away_team} (${m.stage})`;
  useEffect(() => { if (matches.length && !mid) setMid(String(matches[matches.length - 1].match_id)); }, [matches]);
  const match = matches.find((m) => String(m.match_id) === mid);
  useEffect(() => { if (match) { setSide(match.home_team); api.advancedMatchMetrics(parseInt(mid)).then((d) => setMetrics(d.metrics)).catch(() => setMetrics(null)); } }, [mid]);
  if (!matches.length) return <Spinner />;
  return (
    <div className="space-y-4">
      <Card>
        <div className="grid gap-3 sm:grid-cols-[2fr_1fr]">
          <Select label="Match" value={mid} onChange={setMid} options={matches.map((m) => ({ value: String(m.match_id), label: labelOf(m) }))} />
          {match && <Select label="Team" value={side} onChange={setSide} options={[match.home_team, match.away_team]} />}
        </div>
      </Card>
      {match && side && (
        <div className="grid gap-4 lg:grid-cols-2">
          <Card title={`${side} — shot map`}>
            <PitchImg src={imgUrl(`/api/advanced/match/${mid}/shotmap.png?team=${encodeURIComponent(side)}`)} alt="shot map" />
          </Card>
          <Card title={`${side} — pass network`}>
            <PitchImg src={imgUrl(`/api/advanced/match/${mid}/passnetwork.png?team=${encodeURIComponent(side)}`)} alt="pass network" />
          </Card>
        </div>
      )}
      {metrics && (
        <Card title="Match metric breakdown (both teams)">
          <DataTable
            columns={[{ key: "metric", label: "Metric" }, ...Object.keys(metrics).map((t) => ({ key: t, label: t }))]}
            rows={Object.keys(Object.values(metrics)[0] as any).map((field) => ({
              metric: field, ...Object.fromEntries(Object.entries(metrics).map(([t, v]: any) => [t, typeof v[field] === "number" ? v[field].toFixed?.(2) ?? v[field] : v[field]])),
            }))}
          />
        </Card>
      )}
    </div>
  );
}

function PlayerRadars({ year, players }: { year: string; players: any[] }) {
  const pool = useMemo(() => players.filter((p) => p.matches >= 2), [players]);
  const [filterTeam, setFilterTeam] = useState("All");
  const teamOpts = useMemo(() => ["All", ...Array.from(new Set(pool.map((p) => p.team))).sort()], [pool]);
  const subset = filterTeam === "All" ? pool : pool.filter((p) => p.team === filterTeam);
  const [player, setPlayer] = useState("");
  useEffect(() => { if (subset.length) setPlayer(subset[0].player); }, [filterTeam, pool]);
  if (!pool.length) return <Spinner />;
  const prow = players.find((p) => p.player === player);
  return (
    <div className="space-y-4">
      <Card>
        <div className="grid gap-3 sm:grid-cols-2">
          <Select label="Filter by team" value={filterTeam} onChange={setFilterTeam} options={teamOpts} />
          <Select label="Player" value={player} onChange={setPlayer} options={subset.map((p) => p.player)} />
        </div>
      </Card>
      <div className="grid gap-4 lg:grid-cols-2">
        <Card title="Percentile radar vs WC players">
          {player && <PitchImg src={imgUrl(`/api/advanced/player/pizza.png?player=${encodeURIComponent(player)}&year=${year}`)} alt="player pizza" />}
        </Card>
        {prow && (
          <Card title={prow.player} subtitle={`${prow.team} · ${prow.matches} matches`}>
            <div className="grid grid-cols-2 gap-2">
              <Metric label="Goals" value={prow.goals} accent="teal" />
              <Metric label="xG" value={prow.xg?.toFixed(2)} />
              <Metric label="Assists" value={prow.assists} />
              <Metric label="xG / match" value={prow.xg_per_match?.toFixed(2)} />
              <Metric label="Prog passes/m" value={prow.prog_passes_per_match?.toFixed(2)} />
              <Metric label="Key passes/m" value={prow.key_passes_per_match?.toFixed(2)} />
            </div>
          </Card>
        )}
      </div>
      <Card title="Action heatmap (whole tournament)">
        {player && <PitchImg src={imgUrl(`/api/advanced/player/heatmap.png?player=${encodeURIComponent(player)}&year=${year}`)} alt="player heatmap" />}
      </Card>
      <Card title="Top players by xG">
        <DataTable height={360}
          columns={["player", "team", "matches", "goals", "xg", "assists", "xg_per_match"].map((k) => ({ key: k, label: k }))}
          rows={players.slice(0, 40)} />
      </Card>
    </div>
  );
}
