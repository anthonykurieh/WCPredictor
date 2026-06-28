import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "World Cup 2026 — Match & Tournament Predictor",
  description:
    "Statistical + generative World Cup forecasting: Dixon-Coles, Elo, ML ensemble, Monte-Carlo tournament sim, betting value, and StatsBomb analytics.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}
