# Deploying WC Predictor (Vercel + Render)

The app is split into two deployable pieces so the interactive UI can live on
**Vercel** while the heavy Python model runs on a host that supports a
long-lived server (**Render**, free tier):

```
Browser ──▶ Vercel (Next.js UI)  ──fetch──▶  Render (FastAPI)  ──▶  wcpredictor
            frontend/                          backend/                (Dixon-Coles,
                                                                         Elo, ML, sim,
                                                                         StatsBomb viz)
```

Vercel cannot run the model itself (Streamlit/scientific-Python need a
persistent server and exceed serverless size limits), so it hosts the view layer
and calls the API.

---

## 1. Backend → Render

1. Push this repo to GitHub.
2. In Render: **New ▸ Blueprint**, point at the repo. It reads [`render.yaml`](render.yaml)
   and builds [`backend/Dockerfile`](backend/Dockerfile).
3. On first boot the container runs `python -m wcpredictor.pipeline build`
   (downloads results + fits the models, ~30s) because the model cache is
   git-ignored. It then serves on `/api/*`.
4. Optional env vars (Render dashboard):
   - `ANTHROPIC_API_KEY` — enables AI match previews.
   - `ODDS_API_KEY` — enables live bookmaker odds.
5. Note the service URL, e.g. `https://wcpredictor-api.onrender.com`. Verify
   `…/api/health` returns `{"ok": true}`.

> **StatsBomb Advanced tab:** the 2022/2018 event tables (~200MB) are *not*
> built on boot. The Advanced tab degrades gracefully until you build them on
> the host (`python -m wcpredictor.pipeline advanced 2022`). Everything else
> works out of the box.

> **Free-tier note:** Render free web services sleep after inactivity; the first
> request after idle takes ~30s to wake.

## 2. Frontend → Vercel

1. In Vercel: **Add New ▸ Project**, import the repo.
2. Set **Root Directory** to `frontend`.
3. Add an environment variable:
   - `NEXT_PUBLIC_API_BASE` = your Render URL (no trailing slash).
4. Deploy. Vercel auto-detects Next.js and runs `next build`.

That's it — the Vercel URL is your public app.

---

## Local development

```bash
# backend (port 8000)
python -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt
python -m wcpredictor.pipeline build       # one-time: build the model cache
uvicorn backend.main:app --reload --port 8000

# frontend (port 3000) — in another shell
cd frontend
npm install
echo "NEXT_PUBLIC_API_BASE=http://localhost:8000" > .env.local
npm run dev
```

Open http://localhost:3000.

## The original Streamlit app

Still fully intact and runnable with `./run.sh` (see [README](README.md)). The
new split stack mirrors all seven of its tabs.
