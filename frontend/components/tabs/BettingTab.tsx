"use client";
import { useEffect, useState } from "react";
import { api, Health } from "@/lib/api";
import Plot, { COLORS } from "@/components/Plot";
import {
  Card, Metric, Select, NumberInput, Slider, Button, Spinner, ErrorNote, DataTable, Pct, Info,
} from "@/components/ui";

const SUBS = [
  { id: "rec", label: "📌 Recommendations" },
  { id: "value", label: "🎯 Value finder" },
  { id: "markets", label: "📋 All markets" },
  { id: "card", label: "🃏 Odds card" },
  { id: "convert", label: "🔁 Converter" },
  { id: "staking", label: "📈 Staking sim" },
  { id: "log", label: "📒 Bet log" },
];

export default function BettingTab({ teams, health }: { teams: string[]; health: Health | null }) {
  const [sub, setSub] = useState("value");
  return (
    <div className="space-y-4">
      <Card title="💰 Betting — fair odds, value & staking"
            subtitle="The model's full scoreline distribution → fair (no-vig) odds for every market. Educational tool — bet responsibly.">
        <div className="flex flex-wrap gap-1.5">
          {SUBS.map((s) => (
            <button key={s.id} onClick={() => setSub(s.id)}
              className={`rounded-lg px-3 py-1.5 text-sm ${sub === s.id ? "bg-teal text-black" : "bg-panel2 text-gray-300"}`}>
              {s.label}
            </button>
          ))}
        </div>
      </Card>

      {sub === "rec" && <Recommendations health={health} />}
      {sub === "value" && <ValueFinder teams={teams} />}
      {sub === "markets" && <AllMarkets teams={teams} />}
      {sub === "card" && <OddsCard />}
      {sub === "convert" && <Converter />}
      {sub === "staking" && <Staking />}
      {sub === "log" && <BetLog />}

      <Info>
        ⚠️ For research/education. No model guarantees profit; soccer is high-variance and the market is hard to beat.
        Only stake what you can afford to lose, use fractional Kelly, and track results honestly. 18+ · begambleaware.org
      </Info>
    </div>
  );
}

// --- value finder --------------------------------------------------------
function ValueFinder({ teams }: { teams: string[] }) {
  const [home, setHome] = useState(teams.includes("Brazil") ? "Brazil" : teams[0]);
  const [away, setAway] = useState(teams.includes("Argentina") ? "Argentina" : teams[1]);
  const [neutral] = useState(true);
  const [oh, setOh] = useState(2.6); const [od, setOd] = useState(3.3); const [oa, setOa] = useState(2.7);
  const [bankroll, setBankroll] = useState(1000); const [kelly, setKelly] = useState(0.25);
  const [devig, setDevig] = useState("multiplicative");
  const [res, setRes] = useState<any>(null); const [err, setErr] = useState<string | null>(null); const [loading, setLoading] = useState(false);

  const run = async () => {
    setLoading(true); setErr(null);
    try {
      const r = await api.bettingValue({ home, away, neutral, kelly_frac: kelly, devig, bankroll,
        odds: { [home]: oh, Draw: od, [away]: oa } });
      setRes(r);
    } catch (e: any) { setErr(e.message); } finally { setLoading(false); }
  };
  useEffect(() => { run(); /* eslint-disable-next-line */ }, []);

  return (
    <Card title="Value finder — enter the bookmaker's decimal odds">
      <div className="grid gap-3 sm:grid-cols-[1fr_1fr] lg:grid-cols-[1fr_1fr_auto]">
        <Select label="Team A (home)" value={home} onChange={setHome} options={teams} />
        <Select label="Team B (away)" value={away} onChange={setAway} options={teams} />
      </div>
      <div className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-3">
        <NumberInput label={`${home} odds`} value={oh} step={0.05} onChange={setOh} />
        <NumberInput label="Draw odds" value={od} step={0.05} onChange={setOd} />
        <NumberInput label={`${away} odds`} value={oa} step={0.05} onChange={setOa} />
      </div>
      <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-3">
        <NumberInput label="Bankroll ($)" value={bankroll} step={50} onChange={setBankroll} />
        <Slider label="Kelly fraction" value={kelly} min={0} max={1} step={0.05} onChange={setKelly} fmt={(v) => `${(v * 100).toFixed(0)}%`} />
        <Select label="De-vig" value={devig} onChange={setDevig} options={["multiplicative", "shin"]} />
      </div>
      <div className="mt-3"><Button onClick={run} loading={loading}>Evaluate</Button></div>

      {err && <div className="mt-3"><ErrorNote msg={err} /></div>}
      {res && (
        <div className="mt-4 space-y-3">
          <Info>Book overround (margin): <b><Pct v={res.overround} d={1} /></b> · de-vig: {res.devig}</Info>
          <DataTable
            columns={[
              { key: "selection", label: "Selection" },
              { key: "model_prob", label: "Model %", fmt: (v) => <Pct v={v} d={1} /> },
              { key: "fair_market_prob", label: "Fair mkt %", fmt: (v) => <Pct v={v} d={1} /> },
              { key: "book_odds", label: "Book odds" },
              { key: "model_fair_odds", label: "Model fair odds" },
              { key: "edge", label: "Edge (EV)", fmt: (v) => <span className={v > 0 ? "text-teal" : "text-coral"}>{v >= 0 ? "+" : ""}{(v * 100).toFixed(1)}%</span> },
              { key: "kelly_stake", label: "Kelly stake", fmt: (v) => `$${Math.round(v).toLocaleString()}` },
              { key: "value", label: "", fmt: (v) => (v ? "✅" : "") },
            ]}
            rows={res.rows}
          />
          {res.best.edge > 0
            ? <div className="rounded-lg border border-teal/40 bg-teal/10 px-3 py-2 text-sm text-teal">
                Best value: <b>{res.best.selection}</b> @ {res.best.book_odds} — edge +{(res.best.edge * 100).toFixed(1)}%, stake ${Math.round(res.best.kelly_stake).toLocaleString()} ({(res.best.kelly_pct * 100).toFixed(1)}% of bankroll)
              </div>
            : <Info>No positive-edge bet on the 1X2 market at these prices — the book is ahead.</Info>}
        </div>
      )}
    </Card>
  );
}

// --- all markets ---------------------------------------------------------
function AllMarkets({ teams }: { teams: string[] }) {
  const [home, setHome] = useState(teams.includes("Brazil") ? "Brazil" : teams[0]);
  const [away, setAway] = useState(teams.includes("Argentina") ? "Argentina" : teams[1]);
  const [markets, setMarkets] = useState<any>(null);
  const [which, setWhich] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const run = async () => {
    try { const r = await api.bettingMarkets({ home, away, neutral: true }); setMarkets(r.markets); setWhich(Object.keys(r.markets)[0]); }
    catch (e: any) { setErr(e.message); }
  };
  useEffect(() => { run(); /* eslint-disable-next-line */ }, []);
  return (
    <Card title="All markets — model fair odds (no margin)">
      <div className="grid gap-3 sm:grid-cols-[1fr_1fr_auto] sm:items-end">
        <Select label="Team A" value={home} onChange={setHome} options={teams} />
        <Select label="Team B" value={away} onChange={setAway} options={teams} />
        <Button onClick={run}>Compute</Button>
      </div>
      {err && <div className="mt-3"><ErrorNote msg={err} /></div>}
      {markets && (
        <div className="mt-4 space-y-3">
          <div className="w-72"><Select label="Market" value={which} onChange={setWhich} options={Object.keys(markets)} /></div>
          <DataTable
            columns={[
              { key: "selection", label: "Selection" },
              { key: "prob", label: "Model prob", fmt: (v) => <Pct v={v} d={1} /> },
              { key: "fair_odds", label: "Fair odds" },
            ]}
            rows={markets[which] || []}
          />
        </div>
      )}
    </Card>
  );
}

// --- odds card -----------------------------------------------------------
function OddsCard() {
  const [rows, setRows] = useState<any[] | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { api.oddsCard().then((r) => setRows(r.rows)).catch((e) => setErr(e.message)); }, []);
  if (err) return <ErrorNote msg={err} />;
  if (!rows) return <Spinner label="Pricing every fixture…" />;
  return (
    <Card title="Model odds card — your own 'book' for every WC2026 fixture">
      <DataTable height={520}
        columns={[
          { key: "date", label: "Date" }, { key: "home", label: "Home" }, { key: "away", label: "Away" },
          { key: "home_odds", label: "Home" }, { key: "draw_odds", label: "Draw" }, { key: "away_odds", label: "Away" },
          { key: "o25_odds", label: "O2.5" },
        ]}
        rows={rows} />
    </Card>
  );
}

// --- converter -----------------------------------------------------------
function Converter() {
  const [fmt, setFmt] = useState("decimal");
  const [val, setVal] = useState(2.5);
  const [num, setNum] = useState(3); const [den, setDen] = useState(2);
  const [res, setRes] = useState<any>(null);
  const run = async () => {
    const q = fmt === "fractional" ? `?fmt=fractional&value=0&num=${num}&den=${den}` : `?fmt=${fmt}&value=${val}`;
    setRes(await api.convert(q));
  };
  useEffect(() => { run(); /* eslint-disable-next-line */ }, [fmt, val, num, den]);
  return (
    <Card title="Odds converter" subtitle="Convert between formats and implied probability.">
      <div className="w-72"><Select label="Input format" value={fmt} onChange={setFmt}
        options={[{ value: "decimal", label: "Decimal" }, { value: "american", label: "American" }, { value: "fractional", label: "Fractional" }, { value: "probability", label: "Probability %" }]} /></div>
      <div className="mt-3 grid gap-3 sm:grid-cols-2">
        {fmt === "fractional" ? (
          <>
            <NumberInput label="Numerator" value={num} onChange={setNum} />
            <NumberInput label="Denominator" value={den} onChange={setDen} />
          </>
        ) : (
          <NumberInput label={fmt === "probability" ? "Probability %" : `${fmt} odds`} value={val} step={fmt === "american" ? 5 : 0.05} onChange={setVal} />
        )}
      </div>
      {res && (
        <div className="mt-4 grid grid-cols-3 gap-2">
          <Metric label="Decimal" value={res.decimal.toFixed(3)} accent="teal" />
          <Metric label="American" value={`${res.american >= 0 ? "+" : ""}${res.american.toFixed(0)}`} />
          <Metric label="Implied prob" value={<Pct v={res.prob} d={1} />} />
        </div>
      )}
    </Card>
  );
}

// --- staking simulator ---------------------------------------------------
function Staking() {
  const [edge, setEdge] = useState(0.05); const [odds, setOdds] = useState(2.4);
  const [nBets, setNBets] = useState(200); const [kelly, setKelly] = useState(0.25);
  const [res, setRes] = useState<any>(null); const [loading, setLoading] = useState(false);
  const run = async () => { setLoading(true); try { setRes(await api.stakingSim({ edge, odds, n_bets: nBets, kelly_frac: kelly })); } finally { setLoading(false); } };
  return (
    <Card title="Staking simulator" subtitle="If you held a fixed edge over many bets, how would the bankroll behave?">
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <Slider label="Edge per bet" value={edge} min={0} max={0.2} step={0.01} onChange={setEdge} fmt={(v) => `${(v * 100).toFixed(0)}%`} />
        <Slider label="Avg decimal odds" value={odds} min={1.5} max={5} step={0.1} onChange={setOdds} fmt={(v) => v.toFixed(1)} />
        <Slider label="Number of bets" value={nBets} min={20} max={1000} step={20} onChange={setNBets} />
        <Slider label="Kelly fraction" value={kelly} min={0.05} max={1} step={0.05} onChange={setKelly} fmt={(v) => `${(v * 100).toFixed(0)}%`} />
      </div>
      <div className="mt-3"><Button onClick={run} loading={loading}>Simulate 300 bankroll paths</Button></div>
      {res && (
        <div className="mt-4 space-y-3">
          <div className="grid grid-cols-2 gap-2">
            <Metric label="Flat — median final" value={`$${Math.round(res.flat_median).toLocaleString()}`} sub={`bust risk ${(res.flat_bust_risk * 100).toFixed(0)}%`} />
            <Metric label={`${(kelly * 100).toFixed(0)}%-Kelly — median final`} value={`$${Math.round(res.kelly_median).toLocaleString()}`} sub={`bust risk ${(res.kelly_bust_risk * 100).toFixed(0)}%`} accent="teal" />
          </div>
          <Plot height={320}
            data={[{ y: res.sample_curve, type: "scatter", mode: "lines", line: { color: COLORS.teal }, name: "Sample path" }]}
            layout={{ xaxis: { title: "Bet number" }, yaxis: { title: "Bankroll ($)" } }}
          />
          <Info>Kelly grows faster but with deeper swings; flat is steadier. The honest test is beating the closing line.</Info>
        </div>
      )}
    </Card>
  );
}

// --- recommendations -----------------------------------------------------
function Recommendations({ health }: { health: Health | null }) {
  const [fixtures, setFixtures] = useState<any[]>([]);
  const [odds, setOdds] = useState<Record<string, { Home?: number; Draw?: number; Away?: number }>>({});
  const [bankroll, setBankroll] = useState(1000); const [kelly, setKelly] = useState(0.25);
  const [minEdge, setMinEdge] = useState(3); const [devig, setDevig] = useState("multiplicative");
  const [recs, setRecs] = useState<any[] | null>(null); const [loading, setLoading] = useState(false); const [err, setErr] = useState<string | null>(null);

  useEffect(() => { api.fixtures("?upcoming=true&limit=40").then((r) => setFixtures(r.fixtures)).catch(() => {}); }, []);

  const setOdd = (i: number, k: string, v: string) => {
    const f = parseFloat(v); setOdds({ ...odds, [i]: { ...odds[i], [k]: isNaN(f) ? undefined : f } });
  };
  const scan = async () => {
    setLoading(true); setErr(null);
    const events = fixtures.map((fx, i) => ({ home: fx.home_team, away: fx.away_team, neutral: true,
      odds: { Home: odds[i]?.Home, Draw: odds[i]?.Draw, Away: odds[i]?.Away } }))
      .filter((e) => e.odds.Home || e.odds.Draw || e.odds.Away);
    if (!events.length) { setErr("Enter at least one set of odds."); setLoading(false); return; }
    try { setRecs((await api.scan({ events, bankroll, kelly_frac: kelly, min_edge: minEdge / 100, devig })).recs); }
    catch (e: any) { setErr(e.message); } finally { setLoading(false); }
  };

  return (
    <Card title="Recommendations — find value bets across fixtures"
          subtitle="Enter each book's decimal odds; the model ranks every positive-edge bet with a Kelly stake.">
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <NumberInput label="Bankroll ($)" value={bankroll} step={50} onChange={setBankroll} />
        <Slider label="Kelly fraction" value={kelly} min={0} max={1} step={0.05} onChange={setKelly} fmt={(v) => `${(v * 100).toFixed(0)}%`} />
        <Slider label="Min edge %" value={minEdge} min={0} max={20} step={0.5} onChange={setMinEdge} fmt={(v) => `${v}%`} />
        <Select label="De-vig" value={devig} onChange={setDevig} options={["multiplicative", "shin"]} />
      </div>

      <div className="mt-4 overflow-auto rounded-lg border border-line" style={{ maxHeight: 360 }}>
        <table className="data">
          <thead><tr><th>Home</th><th>Away</th><th>Home odds</th><th>Draw odds</th><th>Away odds</th></tr></thead>
          <tbody>
            {fixtures.map((fx, i) => (
              <tr key={i}>
                <td>{fx.home_team}</td><td>{fx.away_team}</td>
                {["Home", "Draw", "Away"].map((k) => (
                  <td key={k}>
                    <input type="number" step={0.05} placeholder="—"
                      onChange={(e) => setOdd(i, k, e.target.value)}
                      className="w-20 rounded border border-line bg-panel2 px-2 py-1 text-xs text-gray-100 outline-none focus:border-teal" />
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="mt-3"><Button onClick={scan} loading={loading}>🔎 Scan entered odds</Button></div>

      {err && <div className="mt-3"><ErrorNote msg={err} /></div>}
      {recs && recs.length > 0 && (
        <div className="mt-4">
          <div className="mb-2 text-sm text-teal">{recs.length} value bet(s) found — ranked by edge.</div>
          <DataTable
            columns={[
              { key: "match", label: "Match" }, { key: "selection", label: "Selection" }, { key: "odds", label: "Odds" },
              { key: "model_prob", label: "Model %", fmt: (v) => <Pct v={v} /> },
              { key: "fair_mkt_prob", label: "Fair %", fmt: (v) => <Pct v={v} /> },
              { key: "edge", label: "Edge", fmt: (v) => <span className="text-teal">+{(v * 100).toFixed(1)}%</span> },
              { key: "stake", label: "Stake", fmt: (v) => `$${Math.round(v).toLocaleString()}` },
            ]}
            rows={recs}
          />
        </div>
      )}
      {recs && recs.length === 0 && <div className="mt-3"><Info>No bets cleared your minimum-edge threshold at those prices.</Info></div>}
    </Card>
  );
}

// --- bet log -------------------------------------------------------------
function BetLog() {
  const [data, setData] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const load = () => api.betlog().then(setData).catch((e) => setErr(e.message));
  useEffect(() => { load(); }, []);
  if (err) return <ErrorNote msg={err} />;
  if (!data) return <Spinner />;
  const perf = data.performance;
  return (
    <Card title="Bet log & track record" subtitle="Log placed bets and settle them — the honest way to learn if picks make money.">
      {data.rows.length === 0
        ? <Info>No bets logged yet. Use Recommendations to scan, then add candidates from the API.</Info>
        : <DataTable height={320}
            columns={["date", "match", "market", "selection", "odds", "model_prob", "stake", "result"].map((k) => ({ key: k, label: k }))}
            rows={data.rows} />}
      {perf?.settled > 0 && (
        <div className="mt-4 space-y-3">
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            <Metric label="Settled bets" value={perf.settled} />
            <Metric label="Hit rate" value={<Pct v={perf.hit_rate} />} />
            <Metric label="Profit" value={`$${Math.round(perf.profit).toLocaleString()}`} accent={perf.profit >= 0 ? "teal" : "coral"} />
            <Metric label="ROI / yield" value={`${perf.roi_yield >= 0 ? "+" : ""}${(perf.roi_yield * 100).toFixed(1)}%`} />
          </div>
          <Plot height={300}
            data={[{ y: perf.curve, type: "scatter", mode: "lines", line: { color: COLORS.teal } }]}
            layout={{ xaxis: { title: "Settled bet #" }, yaxis: { title: "Bankroll ($)" } }}
          />
        </div>
      )}
    </Card>
  );
}
