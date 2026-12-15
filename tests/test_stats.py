"""Batting/bowling aggregates against hand-computed answers, plus rating invariants."""

import pytest

from auctioniq.stats.core import batting_stats, bowling_stats, league_baselines, team_record
from auctioniq.stats.profile import leaderboard, player_profile, resolve_player
from auctioniq.stats.ratings import recency_weights, runs_above_average, weighted_ratings


def _row(df, pid, **filters):
    df = df[df["player_id"] == pid]
    for k, v in filters.items():
        df = df[df[k] == v]
    assert len(df) == 1, df
    return df.iloc[0]


def test_batting_hand(hand_ds):
    b = batting_stats(hand_ds)
    a1 = _row(b, "id_A1")
    # 4, wide(not faced), nb+6 (faced), legbyes, caught. Super-over six excluded.
    assert (a1["balls"], a1["runs"], a1["outs"], a1["fours"], a1["sixes"]) == (4, 10, 1, 1, 1)
    assert a1["strike_rate"] == 250.0 and a1["dots"] == 2
    a3 = _row(b, "id_A3")
    assert (a3["balls"], a3["runs"], a3["outs"]) == (1, 1, 1)  # run out at non-striker's end
    a4 = _row(b, "id_A4")
    assert a4["outs"] == 0 and a4["average"] != a4["average"]  # NaN average when not out
    b1 = _row(b, "id_B1")
    assert (b1["runs"], b1["outs"]) == (11, 0)  # retired hurt isn't out


def test_bowling_hand(hand_ds):
    w = bowling_stats(hand_ds)
    b1 = _row(w, "id_B1")
    assert (b1["balls"], b1["runs_conceded"], b1["wickets"], b1["dots"]) == (6, 13, 1, 4)
    assert b1["economy"] == 13.0
    b3 = _row(w, "id_B3")
    assert (b3["balls"], b3["runs_conceded"], b3["wickets"]) == (6, 7, 1)  # byes excluded


def test_phase_split(hand_ds):
    b = batting_stats(hand_ds, by=["phase"])
    a2_death = _row(b, "id_A2", phase="death")
    assert (a2_death["balls"], a2_death["runs"], a2_death["outs"]) == (2, 6, 1)


def test_team_record(hand_ds):
    assert team_record(hand_ds, "id_A1")["win_pct"] == 100.0
    assert team_record(hand_ds, "id_B1")["wins"] == 0


def test_recency_weights():
    import pandas as pd
    w = recency_weights(pd.Series([2024, 2022, 2020]), 2024, 2.0)
    assert list(w.round(3)) == [1.0, 0.5, 0.25]


def test_raa_sums_to_zero(league_ds):
    """By construction, the league as a whole is exactly average in every season-phase."""
    bat, bowl = runs_above_average(league_ds)
    assert abs((bat["runs"] - bat["exp_runs"]).sum()) < 1e-6
    assert abs((bowl["exp_runs"] - bowl["runs"]).sum()) < 1e-6
    assert abs((bowl["wkts"] - bowl["exp_wkts"]).sum()) < 1e-6


def test_shrinkage_pulls_small_samples_to_league(league_ds):
    rb, _ = weighted_ratings(league_ds, k_bat=0)
    rb_s, _ = weighted_ratings(league_ds, k_bat=10_000)
    m = rb.merge(rb_s, on=["player_id", "phase"], suffixes=("", "_s"))
    m = m[m["phase"] == "all"]
    gap_raw = (m["strike_rate"] - m["league_strike_rate"]).abs().mean()
    gap_shrunk = (m["strike_rate_s"] - m["league_strike_rate_s"]).abs().mean()
    assert gap_shrunk < gap_raw * 0.2


def test_ref_season_excludes_future(league_ds):
    rb, _ = weighted_ratings(league_ds, ref_season=2021)
    full, _ = weighted_ratings(league_ds)
    assert rb["balls"].sum() < full["balls"].sum()


def test_baselines_shape(league_ds):
    base = league_baselines(league_ds)
    assert set(base["phase"]) == {"powerplay", "middle", "death"}
    assert (base["bat_rpb"] > 0).all()


def test_profile_and_leaderboard(league_ds):
    p = player_profile(league_ds, "P Player_10")
    assert p["role"] == "bowler"
    assert p["bowling"]["career"]["wickets"] > 0
    assert {r["phase"] for r in p["bowling"]["rating"]} >= {"all", "death"}
    rows = leaderboard(league_ds, kind="bowling", metric="economy", phase="death", min_balls=30)
    econ = [r["economy"] for r in rows]
    assert econ == sorted(econ)


def test_resolve_player_ambiguous(league_ds):
    with pytest.raises(LookupError, match="ambiguous"):
        resolve_player(league_ds, "Player_1")
    with pytest.raises(LookupError, match="No player"):
        resolve_player(league_ds, "Nobody")
