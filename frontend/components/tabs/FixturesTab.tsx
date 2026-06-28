"use client";
import { useEffect, useState } from "react";
import { api, Fixture } from "@/lib/api";
import { Card, Spinner, ErrorNote, DataTable, Pct } from "@/components/ui";

export default function FixturesTab() {
  const [rows, setRows] = useState<Fixture[] | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    api.fixtures("?upcoming=true&predictions=true&limit=200")
      .then((r) => setRows(r.fixtures)).catch((e) => setErr(e.message));
  }, []);

  if (err) return <ErrorNote msg={err} />;
  if (!rows) return <Spinner label="Predicting every upcoming fixture…" />;

  return (
    <Card title="WC 2026 schedule & quick predictions" subtitle={`${rows.length} upcoming fixtures.`}>
      <DataTable
        height={620}
        columns={[
          { key: "date", label: "Date" },
          { key: "home_team", label: "Home" },
          { key: "away_team", label: "Away" },
          { key: "city", label: "Venue" },
          { key: "p_home", label: "Home%", fmt: (v) => <Pct v={v} /> },
          { key: "p_draw", label: "Draw%", fmt: (v) => <Pct v={v} /> },
          { key: "p_away", label: "Away%", fmt: (v) => <Pct v={v} /> },
          { key: "score", label: "Score" },
        ]}
        rows={rows}
      />
    </Card>
  );
}
