"""Core batting and bowling aggregates, sliceable by phase and season.

All functions take a :class:`~auctioniq.data.pipeline.Dataset` and return tidy DataFrames
keyed by ``player_id`` plus any requested ``by`` columns (``"phase"``, ``"season"``).
Super overs are excluded everywhere: they're not representative of normal play.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from ..data.pipeline import Dataset

GroupBy = Sequence[str]


def _deliveries(
    ds: Dataset, seasons: Sequence[int] | None = None, phase: str | None = None
) -> pd.DataFrame:
    d = ds.deliveries[~ds.deliveries["super_over"]]
    if seasons is not None:
        d = d[d["season"].isin(list(seasons))]
    if phase is not None:
        d = d[d["phase"] == phase]
    return d


def _dismissals(
    ds: Dataset, seasons: Sequence[int] | None = None, phase: str | None = None
) -> pd.DataFrame:
    w = ds.dismissals
    if w.empty:
        return w
    w = w[~w["super_over"]]
    if seasons is not None:
        w = w[w["season"].isin(list(seasons))]
    if phase is not None:
        w = w[w["phase"] == phase]
    return w


def _safe_div(a: pd.Series, b: pd.Series, scale: float = 1.0) -> pd.Series:
    a = a.astype(float)
    b = b.astype(float)
    return (scale * a / b.replace(0, np.nan)).round(2)


def batting_stats(
    ds: Dataset,
    by: GroupBy = (),
    seasons: Sequence[int] | None = None,
    phase: str | None = None,
) -> pd.DataFrame:
    keys = ["batter_id", *by]
    d = _deliveries(ds, seasons, phase)
    faced = d[d["ball_faced"]]

    agg = faced.groupby(keys).agg(
        balls=("ball_faced", "size"),
        runs=("runs_batter", "sum"),
        fours=("is_four", "sum"),
        sixes=("is_six", "sum"),
        dots=("runs_batter", lambda s: int((s == 0).sum())),
    )
    # Innings = distinct (match, innings) where the player faced a ball.
    innings = faced.groupby(keys)[["match_id", "innings"]].apply(
        lambda g: len(g.drop_duplicates())
    )
    agg["innings"] = innings

    # Per-innings scores for 30+/50+ counts and high score (only meaningful unsliced by phase).
    per_inn = faced.groupby([*keys, "match_id", "innings"])["runs_batter"].sum()
    milestones = per_inn.groupby(level=keys).agg(
        high_score="max",
        scores_30_plus=lambda s: int((s >= 30).sum()),
        scores_50_plus=lambda s: int((s >= 50).sum()),
    )
    agg = agg.join(milestones)

    w = _dismissals(ds, seasons, phase)
    if not w.empty:
        outs = (
            w[w["counts_as_out"]]
            .rename(columns={"player_out_id": "batter_id"})
            .groupby(keys)
            .size()
            .rename("outs")
        )
        agg = agg.join(outs, how="left")
    else:
        agg["outs"] = 0
    agg["outs"] = agg["outs"].fillna(0).astype(int)

    agg["average"] = _safe_div(agg["runs"], agg["outs"])
    agg["strike_rate"] = _safe_div(agg["runs"], agg["balls"], 100)
    agg["boundary_pct"] = _safe_div(agg["fours"] + agg["sixes"], agg["balls"], 100)
    agg["dot_pct"] = _safe_div(agg["dots"], agg["balls"], 100)
    agg["balls_per_boundary"] = _safe_div(agg["balls"], agg["fours"] + agg["sixes"])
    return agg.reset_index().rename(columns={"batter_id": "player_id"})


def bowling_stats(
    ds: Dataset,
    by: GroupBy = (),
    seasons: Sequence[int] | None = None,
    phase: str | None = None,
) -> pd.DataFrame:
    keys = ["bowler_id", *by]
    d = _deliveries(ds, seasons, phase)

    agg = d.groupby(keys).agg(
        balls=("legal_ball", "sum"),
        runs_conceded=("bowler_runs", "sum"),
        fours_conceded=("is_four", "sum"),
        sixes_conceded=("is_six", "sum"),
        wides=("wides", lambda s: int((s > 0).sum())),
        noballs=("noballs", lambda s: int((s > 0).sum())),
    )
    legal = d[d["legal_ball"]]
    dots = legal.assign(dot=legal["bowler_runs"] == 0).groupby(keys)["dot"].sum().rename("dots")
    agg = agg.join(dots)
    agg["dots"] = agg["dots"].fillna(0).astype(int)
    agg["innings"] = d.groupby(keys)[["match_id", "innings"]].apply(
        lambda g: len(g.drop_duplicates())
    )

    w = _dismissals(ds, seasons, phase)
    if not w.empty:
        wk = w[w["credited_to_bowler"]].groupby(
            ["bowler_id", *by]
        ).size().rename("wickets")
        agg = agg.join(wk, how="left")
    else:
        agg["wickets"] = 0
    agg["wickets"] = agg["wickets"].fillna(0).astype(int)

    agg["overs"] = (agg["balls"] // 6) + (agg["balls"] % 6) / 10  # cricket notation, e.g. 3.4
    agg["economy"] = _safe_div(agg["runs_conceded"], agg["balls"], 6)
    agg["average"] = _safe_div(agg["runs_conceded"], agg["wickets"])
    agg["strike_rate"] = _safe_div(agg["balls"], agg["wickets"])
    agg["dot_pct"] = _safe_div(agg["dots"], agg["balls"], 100)
    agg["boundary_pct"] = _safe_div(
        agg["fours_conceded"] + agg["sixes_conceded"], agg["balls"], 100
    )
    return agg.reset_index().rename(columns={"bowler_id": "player_id"})


def league_baselines(ds: Dataset, by: GroupBy = ("season", "phase")) -> pd.DataFrame:
    """League-wide per-ball rates, used as the 'average player' benchmark.

    Columns: ``bat_rpb`` (batter runs per ball faced), ``bat_opb`` (outs per ball faced),
    ``bowl_rpb`` (runs conceded per legal ball), ``bowl_wpb`` (bowler wickets per legal ball).
    """
    keys = list(by)
    d = _deliveries(ds)
    faced = d[d["ball_faced"]].groupby(keys).agg(
        bat_balls=("ball_faced", "size"), bat_runs=("runs_batter", "sum")
    )
    bowl = d.groupby(keys).agg(bowl_balls=("legal_ball", "sum"), bowl_runs=("bowler_runs", "sum"))
    w = _dismissals(ds)
    outs = w[w["counts_as_out"]].groupby(keys).size().rename("outs")
    wkts = w[w["credited_to_bowler"]].groupby(keys).size().rename("wkts")
    base = faced.join(bowl).join(outs).join(wkts).fillna(0)
    base["bat_rpb"] = base["bat_runs"] / base["bat_balls"]
    base["bat_opb"] = base["outs"] / base["bat_balls"]
    base["bowl_rpb"] = base["bowl_runs"] / base["bowl_balls"]
    base["bowl_wpb"] = base["wkts"] / base["bowl_balls"]
    return base[["bat_rpb", "bat_opb", "bowl_rpb", "bowl_wpb"]].reset_index()


def team_record(ds: Dataset, player_id: str, seasons: Sequence[int] | None = None) -> dict:
    """Win record of the player's team in matches the player was in the squad.

    Caveat: this mostly measures the *team*, not the player. Reported for context only.
    """
    app = ds.appearances[ds.appearances["player_id"] == player_id]
    m = ds.matches.merge(app[["match_id", "team"]], on="match_id")
    if seasons is not None:
        m = m[m["season"].isin(list(seasons))]
    decided = m[m["winner"].notna()]
    wins = int((decided["winner"] == decided["team"]).sum())
    return {
        "matches": int(len(m)),
        "decided": int(len(decided)),
        "wins": wins,
        "win_pct": round(100 * wins / len(decided), 1) if len(decided) else None,
    }
