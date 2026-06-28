"""WC 2026 stadium / venue reference data.

Curated facts for the 16 host stadiums: location, altitude, playing surface, and
roof. These drive the venue signals (altitude, heat-shelter, travel distance,
pitch surface). Surfaces note that several NFL stadiums are normally artificial
turf — for the World Cup FIFA mandates grass, so a temporary natural/hybrid
pitch is installed over the turf base, which can play slightly differently
(less-established root, unfamiliar bounce/speed).

Keyed by the `city` string used in the fixtures dataset so it joins directly.
Altitudes in metres; surface ∈ {natural, hybrid, temporary}; roof ∈ {open,
retractable, fixed}. `climate_sheltered` = roof can blunt heat/rain.
"""
from __future__ import annotations

# city -> stadium attributes
VENUES = {
    # --- Canada ---
    "Toronto":        dict(stadium="BMO Field",          lat=43.633, lon=-79.418, altitude=76,   surface="temporary", roof="open",        climate_sheltered=False),
    "Vancouver":      dict(stadium="BC Place",           lat=49.277, lon=-123.112, altitude=3,    surface="temporary", roof="retractable", climate_sheltered=True),
    # --- Mexico ---
    "Mexico City":    dict(stadium="Estadio Azteca",     lat=19.303, lon=-99.150, altitude=2240,  surface="natural",   roof="open",        climate_sheltered=False),
    "Zapopan":        dict(stadium="Estadio Akron",      lat=20.681, lon=-103.463, altitude=1560, surface="natural",   roof="open",        climate_sheltered=False),
    "Guadalupe":      dict(stadium="Estadio BBVA",       lat=25.669, lon=-100.244, altitude=500,  surface="natural",   roof="open",        climate_sheltered=False),
    # --- United States ---
    "East Rutherford":dict(stadium="MetLife Stadium",    lat=40.814, lon=-74.074, altitude=7,     surface="temporary", roof="open",        climate_sheltered=False),
    "Arlington":      dict(stadium="AT&T Stadium",       lat=32.748, lon=-97.093, altitude=160,   surface="temporary", roof="retractable", climate_sheltered=True),
    "Atlanta":        dict(stadium="Mercedes-Benz Stadium", lat=33.755, lon=-84.401, altitude=320, surface="temporary", roof="retractable", climate_sheltered=True),
    "Houston":        dict(stadium="NRG Stadium",        lat=29.685, lon=-95.411, altitude=15,    surface="natural",   roof="retractable", climate_sheltered=True),
    "Kansas City":    dict(stadium="Arrowhead Stadium",  lat=39.049, lon=-94.484, altitude=270,   surface="natural",   roof="open",        climate_sheltered=False),
    "Miami Gardens":  dict(stadium="Hard Rock Stadium",  lat=25.958, lon=-80.239, altitude=3,     surface="natural",   roof="open",        climate_sheltered=False),
    "Foxborough":     dict(stadium="Gillette Stadium",   lat=42.091, lon=-71.264, altitude=86,    surface="temporary", roof="open",        climate_sheltered=False),
    "Philadelphia":   dict(stadium="Lincoln Financial Field", lat=39.901, lon=-75.168, altitude=12, surface="hybrid",  roof="open",        climate_sheltered=False),
    "Seattle":        dict(stadium="Lumen Field",        lat=47.595, lon=-122.332, altitude=5,    surface="temporary", roof="open",        climate_sheltered=False),
    "Santa Clara":    dict(stadium="Levi's Stadium",     lat=37.403, lon=-121.970, altitude=4,    surface="natural",   roof="open",        climate_sheltered=False),
    "Inglewood":      dict(stadium="SoFi Stadium",       lat=33.953, lon=-118.339, altitude=30,   surface="temporary", roof="fixed",       climate_sheltered=True),
}

# Nations whose players are broadly acclimatised to altitude (home leagues /
# regular high-altitude competition) — they pay little or no altitude penalty.
ALTITUDE_ACCLIMATISED = {
    "Mexico", "Bolivia", "Ecuador", "Colombia", "Peru", "Costa Rica",
    "Guatemala", "Honduras", "Iran", "Saudi Arabia",
}


def get(city: str) -> dict | None:
    return VENUES.get(city)


def surface_note(city: str) -> str:
    v = VENUES.get(city)
    if not v:
        return ""
    notes = {"natural": "established natural grass",
             "hybrid": "hybrid (grass + stitched synthetic) — durable, true bounce",
             "temporary": "temporary grass laid over artificial turf for the WC"}
    roof = {"open": "open air", "retractable": "retractable roof", "fixed": "fixed roof"}
    return f"{v['stadium']}: {notes[v['surface']]}; {roof[v['roof']]}; {v['altitude']} m"
