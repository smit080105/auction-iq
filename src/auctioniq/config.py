"""Project-wide constants and paths.

Everything tunable lives here so modelling assumptions are visible in one place.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("AUCTIONIQ_DATA_DIR", PROJECT_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
AUCTION_DIR = DATA_DIR / "auctions"

# Cricsheet download URLs (ball-by-ball JSON, one file per match).
LEAGUES: dict[str, str] = {
    "ipl": "https://cricsheet.org/downloads/ipl_json.zip",
    "wpl": "https://cricsheet.org/downloads/wpl_json.zip",
    # Syed Mushtaq Ali Trophy: India's domestic T20, used for uncapped players (Phase 4).
    "smat": "https://cricsheet.org/downloads/sma_json.zip",
}

# T20 phases, by 0-based over number.
PHASES: dict[str, range] = {
    "powerplay": range(0, 6),
    "middle": range(6, 15),
    "death": range(15, 20),
}

# Dismissals credited to the bowler (run outs, retirements etc. are not).
BOWLER_WICKET_KINDS = frozenset(
    {"bowled", "caught", "caught and bowled", "lbw", "stumped", "hit wicket"}
)

# --- Modelling assumptions (calibrated in Phase 2) -------------------------------------------
# Recency: a season's weight halves every RECENCY_HALF_LIFE seasons.
RECENCY_HALF_LIFE = 2.0
# Empirical-Bayes shrinkage: a player's rate is blended with the league rate as if the
# player had this many extra balls at league average. Bigger = more sceptical of small samples.
SHRINK_BALLS_BATTING = 120
SHRINK_BALLS_BOWLING = 120
# Approximate run value of one wicket in T20, used in bowling runs-above-average.
WICKET_RUN_VALUE = 6.0
