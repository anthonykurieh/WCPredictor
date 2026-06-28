// Typed client for the WC Predictor FastAPI backend.
export const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE?.replace(/\/$/, "") || "http://localhost:8000";

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail || detail;
    } catch {}
    throw new Error(detail);
  }
  return res.json();
}

export const get = <T>(p: string) => req<T>(p);
export const post = <T>(p: string, body: unknown) =>
  req<T>(p, { method: "POST", body: JSON.stringify(body) });
export const put = <T>(p: string, body: unknown) =>
  req<T>(p, { method: "PUT", body: JSON.stringify(body) });

export const imgUrl = (path: string) => `${API_BASE}${path}`;

// --- shared types --------------------------------------------------------
export type Triple = [number, number, number];

export interface Health {
  ok: boolean; model_loaded: boolean; llm: boolean; odds_api: boolean;
}

export interface PredictResp {
  home: string; away: string; neutral: boolean;
  summary: {
    p_home: number; p_draw: number; p_away: number;
    exp_home_goals: number; exp_away_goals: number;
    most_likely_score: string; top_scores: [string, number][];
    "over_2.5": number; btts_yes: number;
  };
  blended_1x2: Triple; base_1x2: Triple; elo_1x2: Triple;
  matrix: number[][];
  over_under: Record<string, { over: number; under: number }>;
  btts_yes: number;
  signals: { home_mult: number; away_mult: number; rows: SignalRow[]; city: string | null };
  explain: Decompose;
  sensitivity: { factor: string; p_home: number; delta: number }[];
}

export interface SignalRow { signal: string; home_x: number; away_x: number; note: string; }

export interface Decompose {
  home_team: string; away_team: string; neutral: boolean;
  home: { components: Comp[]; xg: number };
  away: { components: Comp[]; xg: number };
  blend: { dc_weight: number; elo_weight: number; dc_1x2: Triple; elo_1x2: Triple; blended_1x2: Triple };
  elo: { home_elo: number; away_elo: number; diff: number };
}
export interface Comp { name: string; log_effect: number; multiplier: number; }

export interface Vote {
  members: Record<string, Triple>;
  ensemble: Triple; method: string;
  weights: Record<string, number>;
  hard_votes: { home: number; draw: number; away: number };
  agreement: number;
}

export interface SimResp {
  iterations: number;
  rows: SimRow[];
  summary: {
    favourite: string; favourite_prob: number; effective_contenders: number;
    probability_mass_top5: number; entropy_ratio: number;
  };
  convergence: { team: string; p_winner: number; ci_low: number; ci_high: number }[];
}
export interface SimRow {
  team: string; p_R32: number; p_R16: number; p_QF: number;
  p_SF: number; p_final: number; p_winner: number;
}

export interface Fixture {
  date: string; home_team: string; away_team: string; city: string; country: string;
  neutral: boolean; played: boolean; home_score: number | null; away_score: number | null;
  p_home?: number; p_draw?: number; p_away?: number; score?: string;
}

export interface RatingRow { team: string; elo: number; attack: number; defence: number; }

export const api = {
  health: () => get<Health>("/api/health"),
  teams: () => get<{ teams: string[] }>("/api/teams"),
  predict: (body: unknown) => post<PredictResp>("/api/predict", body),
  ensemble: (body: unknown) => post<Vote>("/api/ensemble", body),
  fixtures: (q: string) => get<{ fixtures: Fixture[] }>(`/api/fixtures${q}`),
  sim: (iterations: number) => post<SimResp>("/api/sim", { iterations }),
  ablation: (iterations: number) =>
    post<{ rows: Record<string, number | string>[]; columns: string[] }>("/api/ablation", { iterations }),
  ratings: () => get<{ rows: RatingRow[] }>("/api/ratings"),
  observability: () => get<any>("/api/observability"),
  backtest: () => post<any>("/api/backtest?cutoff=2022-06-01", {}),
  leaderboard: () => post<any>("/api/leaderboard?cutoff=2022-06-01", {}),
  bettingValue: (body: unknown) => post<any>("/api/betting/value", body),
  bettingMarkets: (body: unknown) => post<any>("/api/betting/markets", body),
  oddsCard: () => get<any>("/api/betting/oddscard"),
  scan: (body: unknown) => post<any>("/api/betting/scan", body),
  stakingSim: (body: unknown) => post<any>("/api/betting/staking-sim", body),
  convert: (q: string) => get<any>(`/api/betting/convert${q}`),
  betlog: () => get<any>("/api/betting/log"),
  betlogAdd: (rows: unknown[]) => post<any>("/api/betting/log", { rows }),
  betlogSave: (rows: unknown[]) => put<any>("/api/betting/log", { rows }),
  preview: (body: unknown) => post<{ text: string }>("/api/preview", body),
  advancedAvailable: (year: number) => get<{ available: boolean }>(`/api/advanced/available?year=${year}`),
  advancedTeams: (year: number) => get<{ rows: any[] }>(`/api/advanced/teams?year=${year}`),
  advancedPlayers: (year: number) => get<{ rows: any[] }>(`/api/advanced/players?year=${year}`),
  advancedMatches: (year: number) => get<{ rows: any[] }>(`/api/advanced/matches?year=${year}`),
  advancedMatchMetrics: (mid: number) => get<{ metrics: any }>(`/api/advanced/match/${mid}/metrics`),
};
