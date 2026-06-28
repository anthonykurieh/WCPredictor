# WC Predictor API — FastAPI over the wcpredictor package.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg

WORKDIR /app

# System libs needed by matplotlib / scipy wheels are bundled in the slim image
# for these versions; add build tools only if a source build is triggered.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install -r backend/requirements.txt

COPY wcpredictor ./wcpredictor
COPY backend ./backend

RUN chmod +x backend/start.sh
EXPOSE 8000
CMD ["bash", "backend/start.sh"]
