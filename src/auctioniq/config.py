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

# Cricsheet people register: IDs plus alternative names, used to link auction lists.
REGISTER_FILES: dict[str, str] = {
    "people.csv": "https://cricsheet.org/register/people.csv",
    "names.csv": "https://cricsheet.org/register/names.csv",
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

# --- Rating constants -------------------------------------------------------------------------
# Calibrated on IPL 2008-2026 with `auctioniq calibrate` (see stats/calibrate.py); re-run it
# after adding seasons. Values are rounded; the search grid is coarse on purpose.
#
# Recency: a season's weight halves every RECENCY_HALF_LIFE seasons. Chosen by next-season
# prediction error; the error is flat between 2 and 4, so this is not a sensitive choice.
RECENCY_HALF_LIFE = 3.0
# Empirical-Bayes shrinkage: a player's rate is blended with the league rate as if the
# player had this many extra balls at league average. One season of T20 data is noisy, so
# the out-of-sample optimum is strong shrinkage (about two seasons' worth of balls).
SHRINK_BALLS_BATTING = 600
SHRINK_BALLS_BOWLING = 800
# Run value of one wicket by phase, from a first-innings run-expectancy table: the runs a
# side is expected to lose when a wicket falls at that point. Early wickets cost far more.
WICKET_RUN_VALUE: dict[str, float] = {"powerplay": 9.0, "middle": 6.5, "death": 2.0}

# --- Valuation -----------------------------------------------------------------------------
# Auction seasons with a mega auction (every franchise rebuilds; prices behave differently).
# 2028 assumes the usual three-year cycle; update it if the schedule changes.
MEGA_AUCTION_SEASONS = frozenset({2018, 2022, 2025, 2028})
# L2 penalty for the price and sale models (on standardised features). Chosen by backtest.
RIDGE_PENALTY = 10.0
