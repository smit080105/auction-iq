"""Calibrate the rating constants in ``config`` from the data instead of guessing them.

* :func:`wicket_run_value` – the run value of a wicket, from a run-expectancy table.
* :func:`tune_rating_params` – recency half-life and shrinkage, chosen by how well ratings
  built from seasons before *T* predict each player's runs above average in season *T*.

Both are evaluated strictly out of sample: a season is never used to predict itself.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from ..data.pipeline import Dataset
from .core import _deliveries, _dismissals
from .ratings import recency_weights, runs_above_average

MIN_CELL_INNINGS = 30  # run-expectancy cells with fewer innings are too noisy to use


def run_expectancy(ds: Dataset, seasons: Sequence[int] | None = None) -> pd.DataFrame:
    """Mean runs still to come in a first innings, by (over about to start, wickets down).

    Only complete first innings are used (second innings stop when the chase ends, and
    rain-shortened matches have fewer overs). Rows: ``over`` 0–19, ``wickets`` 0–9,
    ``runs_to_come`` and ``innings`` (sample size).
    """
    d = _deliveries(ds, seasons)
    shortened = set(ds.matches.loc[ds.matches["method"].notna(), "match_id"])
    d = d[(d["innings"] == 1) & ~d["match_id"].isin(shortened)].sort_values(
        ["match_id", "over", "ball_seq"]
    )
    w = _dismissals(ds, seasons)
    w = w[(w["innings"] == 1) & w["counts_as_out"]]

    total = d.groupby("match_id")["runs_total"].sum().rename("total")
    per_over = d.groupby(["match_id", "over"])["runs_total"].sum().rename("runs").reset_index()
    per_over["runs_before"] = per_over.groupby("match_id")["runs"].cumsum() - per_over["runs"]
    wk = w.groupby(["match_id", "over"]).size().rename("wk").reset_index()
    per_over = per_over.merge(wk, on=["match_id", "over"], how="left").fillna({"wk": 0})
    per_over["wickets"] = (
        per_over.groupby("match_id")["wk"].cumsum() - per_over["wk"]
    ).astype(int)
    per_over = per_over.join(total, on="match_id")
    per_over["runs_to_come"] = per_over["total"] - per_over["runs_before"]
    return (
        per_over[per_over["wickets"] <= 9]
        .groupby(["over", "wickets"])
        .agg(runs_to_come=("runs_to_come", "mean"), innings=("match_id", "size"))
        .reset_index()
    )


def wicket_run_value(
    ds: Dataset,
    seasons: Sequence[int] | None = None,
    min_cell_innings: int = MIN_CELL_INNINGS,
) -> dict[str, float]:
    """Average runs a batting side loses when a wicket falls, overall and by phase.

    For each wicket that fell in over *o* with *w* already down, its cost is
    ``RE(o, w) − RE(o, w + 1)``: the runs expected from that point with one more
    wicket in hand. Cells with fewer than ``min_cell_innings`` innings are skipped.
    """
    re_ = run_expectancy(ds, seasons)
    re_ = re_[re_["innings"] >= min_cell_innings].set_index(["over", "wickets"])["runs_to_come"]
    cost = (re_ - re_.groupby(level="over").shift(-1)).dropna().rename("cost")

    shortened = set(ds.matches.loc[ds.matches["method"].notna(), "match_id"])
    w = _dismissals(ds, seasons)
    w = w[(w["innings"] == 1) & w["counts_as_out"] & ~w["match_id"].isin(shortened)]
    w = w.sort_values(["match_id", "over", "ball_seq"]).copy()
    # Wickets down when the over started (the RE table is indexed by over start).
    first_in_over = w.groupby(["match_id", "over"]).cumcount()
    w["before_over"] = w.groupby("match_id").cumcount() - first_in_over
    w = w.join(cost, on=["over", "before_over"]).dropna(subset=["cost"])
    out = {"all": round(float(w["cost"].mean()), 2), "n_wickets": int(len(w))}
    for phase, g in w.groupby("phase"):
        out[str(phase)] = round(float(g["cost"].mean()), 2)
    return out


def _player_seasons(
    ds: Dataset, wicket_value: float | dict[str, float] | None
) -> dict[str, pd.DataFrame]:
    bat, bowl = runs_above_average(ds, wicket_value)
    return {
        kind: df.groupby(["player_id", "season"])[["balls", "raa"]].sum().reset_index()
        for kind, df in (("batting", bat), ("bowling", bowl))
    }


def _prediction_error(ps: pd.DataFrame, half_life: float, k: float,
                      targets: Sequence[int], min_balls: int) -> float:
    """Ball-weighted mean squared error of predicted vs actual RAA per 100 balls."""
    sq_err, weight = 0.0, 0.0
    for t in targets:
        hist = ps[ps["season"] < t]
        actual = ps[(ps["season"] == t) & (ps["balls"] >= min_balls)].set_index("player_id")
        w = recency_weights(hist["season"], t - 1, half_life)
        g = hist.assign(wb=w * hist["balls"], wr=w * hist["raa"]).groupby("player_id")[
            ["wb", "wr"]
        ].sum()
        g = g.join(actual[["balls", "raa"]], how="inner")
        if g.empty:
            continue
        pred = 100 * g["wr"] / (g["wb"] + k)
        act = 100 * g["raa"] / g["balls"]
        sq_err += float((g["balls"] * (pred - act) ** 2).sum())
        weight += float(g["balls"].sum())
    return sq_err / weight if weight else float("nan")


def tune_rating_params(
    ds: Dataset,
    wicket_value: float | dict[str, float] | None = None,
    half_lives: Sequence[float] = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0),
    shrink_balls: Sequence[float] = (100, 200, 400, 600, 800, 1000, 1300),
    first_target: int | None = None,
    min_balls: int = 30,
) -> dict[str, object]:
    """Grid-search half-life (shared) and shrinkage (per discipline) on next-season error.

    Returns the best values and the full error grid, so the choice can be inspected.
    """
    seasons = ds.seasons
    if first_target is None:
        first_target = seasons[min(3, len(seasons) - 1)]  # need a few seasons of history
    targets = [s for s in seasons if s >= first_target]
    ps = _player_seasons(ds, wicket_value)

    rows = []
    for kind, frame in ps.items():
        for h in half_lives:
            for k in shrink_balls:
                rows.append({"kind": kind, "half_life": h, "shrink_balls": k,
                             "mse": _prediction_error(frame, h, k, targets, min_balls)})
    grid = pd.DataFrame(rows)
    # One shared half-life: minimise total error, each discipline at its best shrinkage.
    best_per_h = grid.loc[grid.groupby(["kind", "half_life"])["mse"].idxmin()]
    total_by_h = best_per_h.groupby("half_life")["mse"].sum()
    h_best = float(total_by_h.idxmin())
    chosen = best_per_h[best_per_h["half_life"] == h_best].set_index("kind")["shrink_balls"]
    baseline = {
        kind: _prediction_error(frame, h_best, np.inf, targets, min_balls)
        for kind, frame in ps.items()
    }
    best_mse = best_per_h[best_per_h["half_life"] == h_best].set_index("kind")["mse"]
    return {
        "half_life": h_best,
        "shrink_balls_batting": float(chosen["batting"]),
        "shrink_balls_bowling": float(chosen["bowling"]),
        "mse": {k: round(float(v), 2) for k, v in best_mse.items()},
        "mse_predict_zero": {k: round(float(v), 2) for k, v in baseline.items()},
        "target_seasons": [int(targets[0]), int(targets[-1])],
        "grid": grid,
    }
