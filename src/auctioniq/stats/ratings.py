"""Context-adjusted ratings: runs above average, recency weighting and shrinkage.

Raw averages mislead in T20: a death-overs finisher and a powerplay opener face
completely different conditions, the league scoring rate drifts year to year, and a
player with 40 balls can post any number. This module corrects for all three.

* **Runs above average (RAA)** compares each ball to the league average for the same
  season *and* phase. Positive = better than an average player in that situation.
* **Recency weighting** gives each season weight ``0.5 ** (age / half_life)``.
* **Shrinkage** blends a player's rate with the league rate, weighted by sample size,
  so small samples are pulled toward average (empirical-Bayes style).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from ..data.pipeline import Dataset
from .core import _deliveries, _dismissals, league_baselines


def recency_weights(seasons: pd.Series, ref_season: int, half_life: float) -> pd.Series:
    age = (ref_season - seasons).clip(lower=0)
    return np.power(0.5, age / half_life)


def _player_season_phase(ds: Dataset) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Batting and bowling counts per (player, season, phase), joined to league baselines."""
    keys = ["season", "phase"]
    d = _deliveries(ds)
    w = _dismissals(ds)
    base = league_baselines(ds, by=keys)

    faced = d[d["ball_faced"]]
    bat = faced.groupby(["batter_id", *keys]).agg(
        balls=("ball_faced", "size"), runs=("runs_batter", "sum")
    )
    outs = (
        w[w["counts_as_out"]].groupby(["player_out_id", *keys]).size()
        .rename_axis(["batter_id", *keys]).rename("outs")
    )
    bat = bat.join(outs).fillna({"outs": 0}).reset_index()
    bat = bat.rename(columns={"batter_id": "player_id"})
    bat = bat.merge(base, on=keys)

    bowl = d.groupby(["bowler_id", *keys]).agg(
        balls=("legal_ball", "sum"), runs=("bowler_runs", "sum")
    )
    wk = w[w["credited_to_bowler"]].groupby(["bowler_id", *keys]).size().rename("wkts")
    bowl = bowl.join(wk).fillna({"wkts": 0}).reset_index().rename(
        columns={"bowler_id": "player_id"}
    )
    bowl = bowl.merge(base, on=keys)
    return bat, bowl


def runs_above_average(
    ds: Dataset, wicket_value: float | dict[str, float] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per (player, season, phase) batting and bowling runs above average.

    Batting RAA  = runs − expected runs − (outs − expected outs) × wicket value
    Bowling RAA  = (expected runs − runs conceded) + (wickets − expected wickets) × wicket value

    ``wicket_value`` is one number or a ``{phase: runs}`` mapping (default:
    ``config.WICKET_RUN_VALUE``); a wicket costs far more in the powerplay than at the death.
    """
    wv_cfg = config.WICKET_RUN_VALUE if wicket_value is None else wicket_value
    bat, bowl = _player_season_phase(ds)
    if isinstance(wv_cfg, dict):
        missing = set(bat["phase"]) - set(wv_cfg)
        if missing:
            raise ValueError(f"No wicket value for phases {sorted(missing)}")
        wv, wv_bowl = bat["phase"].map(wv_cfg), bowl["phase"].map(wv_cfg)
    else:
        wv = wv_bowl = float(wv_cfg)
    bat["exp_runs"] = bat["balls"] * bat["bat_rpb"]
    bat["exp_outs"] = bat["balls"] * bat["bat_opb"]
    bat["raa"] = (bat["runs"] - bat["exp_runs"]) - (bat["outs"] - bat["exp_outs"]) * wv

    bowl["exp_runs"] = bowl["balls"] * bowl["bowl_rpb"]
    bowl["exp_wkts"] = bowl["balls"] * bowl["bowl_wpb"]
    bowl["raa"] = (bowl["exp_runs"] - bowl["runs"]) + (bowl["wkts"] - bowl["exp_wkts"]) * wv_bowl
    return bat, bowl


def weighted_ratings(
    ds: Dataset,
    ref_season: int | None = None,
    half_life: float = config.RECENCY_HALF_LIFE,
    k_bat: float = config.SHRINK_BALLS_BATTING,
    k_bowl: float = config.SHRINK_BALLS_BOWLING,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recency-weighted, shrunk ratings per (player, phase) and overall (phase='all').

    Returns ``(batting, bowling)`` with columns:

    * ``eff_balls`` – recency-weighted balls (how much evidence we have)
    * ``strike_rate`` / ``economy`` – shrunk toward the weighted league rate
    * ``raa_per_100`` – recency-weighted runs above average per 100 balls, shrunk toward 0
    * ``career_raa`` – plain (unweighted) career total runs above average
    * ``confidence`` – low / medium / high, from raw balls
    """
    if ref_season is None:
        ref_season = int(ds.matches["season"].max())
    bat, bowl = runs_above_average(ds)
    bat = bat[bat["season"] <= ref_season].copy()
    bowl = bowl[bowl["season"] <= ref_season].copy()
    bat["w"] = recency_weights(bat["season"], ref_season, half_life)
    bowl["w"] = recency_weights(bowl["season"], ref_season, half_life)

    def _summarise(df: pd.DataFrame, rate_col: str, base_col: str, k: float, scale: float):
        df = df.assign(
            wb=df["w"] * df["balls"],
            wr=df["w"] * df["runs"],
            wbase=df["w"] * df["balls"] * df[base_col],
            wraa=df["w"] * df["raa"],
        )
        parts = []
        for phase_key, g in [("all", df), *df.groupby("phase")]:
            s = g.groupby("player_id").agg(
                balls=("balls", "sum"), eff_balls=("wb", "sum"), wr=("wr", "sum"),
                wbase=("wbase", "sum"), wraa=("wraa", "sum"), raa=("raa", "sum"),
            )
            league_rate = s["wbase"] / s["eff_balls"].replace(0, np.nan)  # player's own mix
            shrunk = (s["wr"] + k * league_rate) / (s["eff_balls"] + k)
            s[rate_col] = (shrunk * scale).round(2)
            s["league_" + rate_col] = (league_rate * scale).round(2)
            s["raa_per_100"] = (100 * s["wraa"] / (s["eff_balls"] + k)).round(2)
            s["phase"] = phase_key
            parts.append(s.reset_index())
        out = pd.concat(parts, ignore_index=True)
        out["confidence"] = pd.cut(
            out["balls"], [-1, 119, 499, np.inf], labels=["low", "medium", "high"]
        ).astype(str)
        out["eff_balls"] = out["eff_balls"].round(1)
        out["career_raa"] = out.pop("raa").round(1)  # unweighted total, for context
        return out.drop(columns=["wr", "wbase", "wraa"])

    bat_r = _summarise(bat, "strike_rate", "bat_rpb", k_bat, 100)
    bowl_r = _summarise(bowl, "economy", "bowl_rpb", k_bowl, 6)
    # For bowling, the RAA sign already means "good" = positive.
    return bat_r, bowl_r
