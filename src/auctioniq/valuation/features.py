"""Per-player performance features as they stood before an auction.

Everything here is computed from seasons up to ``ref_season`` only, so features for the
auction held before season *S* use ``ref_season = S − 1`` and never see the future.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from ..data.pipeline import Dataset
from ..stats.core import _deliveries
from ..stats.ratings import recency_weights, weighted_ratings

FEATURE_COLUMNS = (
    "bat_raa_per_100", "bat_balls", "bowl_raa_per_100", "bowl_balls",
    "proj_bat_balls", "proj_bowl_balls", "proj_matches",
    "ipl_matches", "seasons_played", "seasons_since_last",
)
VOLUME_FOR_REPLACEMENT = 60  # projected balls a season to count toward replacement level


def _projected_volume(ds: Dataset, ref_season: int, half_life: float) -> pd.DataFrame:
    """Recency-weighted balls faced, balls bowled and matches per season *played*.

    A season counts as played if the player appeared in at least one match, so a
    specialist bowler who rarely bats projects close to zero balls faced.
    """
    app = ds.appearances.merge(ds.matches[["match_id", "season"]], on="match_id")
    app = app[app["season"] <= ref_season]
    played = app.groupby(["player_id", "season"])["match_id"].nunique().rename("matches")

    d = _deliveries(ds)
    d = d[d["season"] <= ref_season]
    faced = d[d["ball_faced"]].groupby(["batter_id", "season"]).size()
    faced = faced.rename_axis(["player_id", "season"]).rename("bat_balls")
    bowled = d.groupby(["bowler_id", "season"])["legal_ball"].sum()
    bowled = bowled.rename_axis(["player_id", "season"]).rename("bowl_balls")

    ps = pd.concat([played, faced, bowled], axis=1).fillna(0)
    ps = ps[ps["matches"] > 0].reset_index()
    ps["w"] = recency_weights(ps["season"], ref_season, half_life)
    agg = ps.assign(
        wb=ps["w"] * ps["bat_balls"], wo=ps["w"] * ps["bowl_balls"], wm=ps["w"] * ps["matches"]
    ).groupby("player_id").agg(
        w=("w", "sum"), wb=("wb", "sum"), wo=("wo", "sum"), wm=("wm", "sum"),
        ipl_matches=("matches", "sum"), seasons_played=("season", "nunique"),
        last_season=("season", "max"),
    )
    return pd.DataFrame({
        "proj_bat_balls": agg["wb"] / agg["w"],
        "proj_bowl_balls": agg["wo"] / agg["w"],
        "proj_matches": agg["wm"] / agg["w"],
        "ipl_matches": agg["ipl_matches"].astype(int),
        "seasons_played": agg["seasons_played"].astype(int),
        "seasons_since_last": (ref_season - agg["last_season"]).astype(int),
    })


def player_features(ds: Dataset, ref_season: int) -> pd.DataFrame:
    """One row per player with IPL data up to ``ref_season``, indexed by ``player_id``.

    * ``*_raa_per_100`` – recency-weighted, shrunk runs above average per 100 balls
    * ``*_balls`` – raw career balls (the evidence behind the rating)
    * ``proj_*`` – expected volume in a season (balls faced / bowled, matches)
    """
    half_life = config.RECENCY_HALF_LIFE
    rb, rw = weighted_ratings(ds, ref_season=ref_season)
    bat = rb[rb["phase"] == "all"].set_index("player_id")
    bowl = rw[rw["phase"] == "all"].set_index("player_id")

    out = _projected_volume(ds, ref_season, half_life)
    out["bat_raa_per_100"] = bat["raa_per_100"].reindex(out.index).fillna(0.0)
    out["bat_balls"] = bat["balls"].reindex(out.index).fillna(0).astype(int)
    out["bowl_raa_per_100"] = bowl["raa_per_100"].reindex(out.index).fillna(0.0)
    out["bowl_balls"] = bowl["balls"].reindex(out.index).fillna(0).astype(int)
    return out[list(FEATURE_COLUMNS)].round(3)


def replacement_level(frame: pd.DataFrame) -> dict[str, float]:
    """Replacement level: the median rating of players teams passed over (went unsold).

    Uses auction entries with IPL history and at least ``VOLUME_FOR_REPLACEMENT`` projected
    balls in the discipline. That is the level a team can sign at the base price.
    """
    unsold = frame[frame["status"] == "unsold"]
    out = {}
    for kind in ("bat", "bowl"):
        regular = unsold[unsold[f"proj_{kind}_balls"] >= VOLUME_FOR_REPLACEMENT]
        out["batting" if kind == "bat" else "bowling"] = (
            round(float(regular[f"{kind}_raa_per_100"].median()), 2) if len(regular) else 0.0
        )
    return out


def add_runs_above_replacement(frame: pd.DataFrame, replacement: dict[str, float]) -> pd.DataFrame:
    """Add ``bat_rar``, ``bowl_rar`` and ``rar``: projected runs above replacement a season.

    ``(rating − replacement) × projected balls / 100`` per discipline, floored at zero (a
    weak batter who bowls well isn't asked to bat, so their batting doesn't cost value).
    Players without IPL data get zero.
    """
    out = frame.copy()
    for kind, key in (("bat", "batting"), ("bowl", "bowling")):
        rar = (out[f"{kind}_raa_per_100"] - replacement[key]) * out[f"proj_{kind}_balls"] / 100
        out[f"{kind}_rar"] = np.maximum(0.0, rar.fillna(0.0)).round(2)
    out["rar"] = out["bat_rar"] + out["bowl_rar"]
    return out


def auction_frame(ds: Dataset, auctions: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    """Auction entries joined to their Cricsheet ID and pre-auction performance features.

    Features for an auction before season *S* use seasons up to *S − 1* only. Players with
    no IPL record get ``has_history = False`` and zeros for the performance columns.
    """
    df = auctions.copy()
    df["source_player_id"] = df["source_player_id"].astype(str)
    # A few official rows carry a base price of 0 (they sold at the minimum): use the
    # season's lowest real base price instead.
    lowest = df[df["base_price_crore"] > 0].groupby("auction_season")["base_price_crore"].min()
    bad = df["base_price_crore"] <= 0
    df.loc[bad, "base_price_crore"] = df.loc[bad, "auction_season"].map(lowest)
    lk = links[["auction_season", "source_player_id", "cricsheet_id", "link_method"]].copy()
    lk["source_player_id"] = lk["source_player_id"].astype(str)
    df = df.merge(lk, on=["auction_season", "source_player_id"], how="left")

    parts = []
    for season, group in df.groupby("auction_season"):
        feats = player_features(ds, int(season) - 1)
        parts.append(group.join(feats, on="cricsheet_id"))
    df = pd.concat(parts, ignore_index=True)
    df["has_history"] = df["ipl_matches"].notna()
    for col in FEATURE_COLUMNS:
        df[col] = df[col].fillna(0)
    for col in ("is_overseas", "capped", "rtm_used"):
        if col in df.columns:
            df[col] = df[col].map({True: True, False: False, "True": True, "False": False})
            df[col] = df[col].fillna(False).astype(bool)
    df["sold"] = df["status"] == "sold"
    return df
