import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./app/**/*.{ts,tsx}",
    "./components/**/*.{ts,tsx}",
    "./lib/**/*.{ts,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        base: "#0b0f14",
        panel: "#11161d",
        panel2: "#161c24",
        line: "#222b36",
        teal: "#2a9d8f",
        sand: "#e9c46a",
        coral: "#e76f51",
        ink: "#264653",
        muted: "#8b97a5",
      },
      fontFamily: {
        sans: ["var(--font-sans)", "system-ui", "sans-serif"],
      },
    },
  },
  plugins: [],
};
export default config;
