"""High-level, JSON-ready views: a full player profile and leaderboards.

These are the functions the Phase 3 agent will call as tools, so every return value is
plain dicts/lists of primitives with no NaN.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import pandas as pd

from ..data.pipeline import Dataset
from .core import batting_stats, bowling_stats, team_record
from .ratings import weighted_ratings

BAT_COLS = ["innings", "runs", "balls", "outs", "average", "strike_rate", "fours", "sixes",
            "boundary_pct", "dot_pct", "high_score", "scores_30_plus", "scores_50_plus"]
BOWL_COLS = ["innings", "overs", "balls", "runs_conceded", "wickets", "economy", "average",
             "strike_rate", "dot_pct", "boundary_pct"]


def _clean(v: Any) -> Any:
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if hasattr(v, "item"):  # numpy scalar
        return _clean(v.item())
    return v


def _records(df: pd.DataFrame, cols: Sequence[str]) -> list[dict[str, Any]]:
    keep = [c for c in cols if c in df.columns]
    return [{k: _clean(v) for k, v in row.items()} for row in df[keep].to_dict("records")]


def _one(df: pd.DataFrame, cols: Sequence[str]) -> dict[str, Any] | None:
    recs = _records(df, cols)
    return recs[0] if recs else None


def resolve_player(ds: Dataset, query: str) -> dict[str, Any]:
    """Map a name (or ID) to exactly one player, or raise with the candidates."""
    if query in set(ds.players["player_id"]):
        return ds.players[ds.players["player_id"] == query].iloc[0].to_dict()
    hits = ds.find_player(query)
    if hits.empty:
        raise LookupError(f"No player matching {query!r}")
    if len(hits) > 1:
        names = ", ".join(sorted(hits["name"].head(10)))
        raise LookupError(f"{query!r} is ambiguous; did you mean one of: {names}")
    return hits.iloc[0].to_dict()


def infer_role(bat_balls: int, bowl_balls: int, matches: int) -> str:
    if matches == 0:
        return "unknown"
    bat_pm, bowl_pm = bat_balls / matches, bowl_balls / matches
    if bowl_pm >= 12 and bat_pm >= 8:
        return "all-rounder"
    if bowl_pm >= 9:
        return "bowler"
    if bat_pm >= 6:
        return "batter"
    return "bowler" if bowl_pm > bat_pm else "batter"


def player_profile(ds: Dataset, query: str, ref_season: int | None = None) -> dict[str, Any]:
    p = resolve_player(ds, query)
    pid = p["player_id"]
    seasons = None if ref_season is None else [s for s in ds.seasons if s <= ref_season]

    bat_all = batting_stats(ds, seasons=seasons)
    bowl_all = bowling_stats(ds, seasons=seasons)
    bat = bat_all[bat_all["player_id"] == pid]
    bowl = bowl_all[bowl_all["player_id"] == pid]

    bat_phase = batting_stats(ds, by=["phase"], seasons=seasons)
    bowl_phase = bowling_stats(ds, by=["phase"], seasons=seasons)
    bat_season = batting_stats(ds, by=["season"], seasons=seasons)
    bowl_season = bowling_stats(ds, by=["season"], seasons=seasons)

    rb, rw = weighted_ratings(ds, ref_season=ref_season)
    rb, rw = rb[rb["player_id"] == pid], rw[rw["player_id"] == pid]

    bat_balls = int(bat["balls"].sum()) if not bat.empty else 0
    bowl_balls = int(bowl["balls"].sum()) if not bowl.empty else 0

    return {
        "player_id": pid,
        "name": p["name"],
        "league": ds.league,
        "last_team": p["last_team"],
        "seasons_played": f"{p['first_season']}–{p['last_season']}",
        "matches": int(p["matches"]),
        "role": infer_role(bat_balls, bowl_balls, int(p["matches"])),
        "batting": {
            "career": _one(bat, BAT_COLS),
            "by_phase": _records(bat_phase[bat_phase["player_id"] == pid], ["phase", *BAT_COLS]),
            "by_season": _records(
                bat_season[bat_season["player_id"] == pid], ["season", *BAT_COLS]
            ),
            "rating": _records(
                rb, ["phase", "balls", "eff_balls", "strike_rate", "league_strike_rate",
                     "raa_per_100", "career_raa", "confidence"]
            ),
        },
        "bowling": {
            "career": _one(bowl, BOWL_COLS),
            "by_phase": _records(
                bowl_phase[bowl_phase["player_id"] == pid], ["phase", *BOWL_COLS]
            ),
            "by_season": _records(
                bowl_season[bowl_season["player_id"] == pid], ["season", *BOWL_COLS]
            ),
            "rating": _records(
                rw, ["phase", "balls", "eff_balls", "economy", "league_economy",
                     "raa_per_100", "career_raa", "confidence"]
            ),
        },
        "team_record_when_in_squad": team_record(ds, pid, seasons),
    }


def leaderboard(
    ds: Dataset,
    kind: str = "batting",
    metric: str = "raa_per_100",
    phase: str = "all",
    min_balls: int = 120,
    top: int = 15,
    ref_season: int | None = None,
    ascending: bool | None = None,
) -> list[dict[str, Any]]:
    """Rank players on a recency-weighted, shrunk rating within a phase."""
    rb, rw = weighted_ratings(ds, ref_season=ref_season)
    df = rb if kind == "batting" else rw
    df = df[(df["phase"] == phase) & (df["balls"] >= min_balls)]
    if metric not in df.columns:
        raise ValueError(f"Unknown metric {metric!r}; choose from {sorted(df.columns)}")
    if ascending is None:
        ascending = kind == "bowling" and metric == "economy"
    df = df.merge(ds.players[["player_id", "name", "last_team", "last_season"]], on="player_id")
    df = df.sort_values(metric, ascending=ascending).head(top)
    cols = ["name", "last_team", "last_season", "balls", metric]
    if metric != "raa_per_100":
        cols.append("raa_per_100")
    cols.append("confidence")
    return _records(df, cols)
