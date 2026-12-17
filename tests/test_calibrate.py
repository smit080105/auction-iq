"""Calibration: run expectancy, wicket value and the rating-parameter search."""

import numpy as np

from auctioniq.stats import calibrate
from auctioniq.stats.ratings import runs_above_average


def test_run_expectancy_falls_with_overs_and_wickets(league_ds):
    re_ = calibrate.run_expectancy(league_ds)
    start = re_[(re_["over"] == 0) & (re_["wickets"] == 0)]["runs_to_come"].iloc[0]
    assert re_[re_["over"] == 15]["runs_to_come"].max() < start  # fewer overs, fewer runs
    at_over_5 = re_[re_["over"] == 5].set_index("wickets")["runs_to_come"]
    assert at_over_5.iloc[0] > at_over_5.iloc[-1]  # more wickets down, fewer runs
    first = re_[(re_["over"] == 0) & (re_["wickets"] == 0)]
    assert first["innings"].iloc[0] == len(league_ds.matches)  # every first innings


def test_wicket_run_value(league_ds):
    wv = calibrate.wicket_run_value(league_ds, min_cell_innings=5)
    assert wv["n_wickets"] > 0
    assert wv["all"] > 0
    assert {"powerplay", "middle"} <= set(wv)


def test_per_phase_wicket_value_keeps_league_at_zero(league_ds):
    wv = {"powerplay": 9.0, "middle": 6.5, "death": 2.0}
    bat, bowl = runs_above_average(league_ds, wicket_value=wv)
    assert abs(bat["raa"].sum()) < 1e-6
    assert abs(bowl["raa"].sum()) < 1e-6
    # A wicket in the powerplay is worth more than one at the death.
    flat, _ = runs_above_average(league_ds, wicket_value=6.0)
    assert not np.allclose(bat["raa"], flat["raa"])


def test_tune_rating_params_picks_from_the_grid(league_ds):
    r = calibrate.tune_rating_params(league_ds, half_lives=(1.0, 3.0), shrink_balls=(50, 500))
    assert r["half_life"] in (1.0, 3.0)
    assert r["shrink_balls_batting"] in (50, 500)
    assert r["shrink_balls_bowling"] in (50, 500)
    grid = r["grid"]
    assert len(grid) == 2 * 2 * 2  # kinds × half-lives × shrinkage
    best_bat = grid[grid["kind"] == "batting"]["mse"].min()
    assert r["mse"]["batting"] >= best_bat - 1e-9
