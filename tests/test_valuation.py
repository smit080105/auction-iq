"""Valuation: leak-free features, the regressions, the price model, backtest and reports."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from auctioniq.valuation import backtest as bt
from auctioniq.valuation import report
from auctioniq.valuation.features import (
    add_runs_above_replacement,
    player_features,
    replacement_level,
)
from auctioniq.valuation.model import (
    ValuationModel,
    _mixture_quantile,
    fit_logistic,
    fit_ridge,
)


def test_features_never_see_later_seasons(league_ds):
    before = player_features(league_ds, 2022)
    d = league_ds.deliveries.copy()
    later = d["season"] > 2022
    d.loc[later, "runs_batter"] = 6  # rewrite the future
    changed = dataclasses.replace(league_ds, deliveries=d)
    pd.testing.assert_frame_equal(before, player_features(changed, 2022))


def test_projected_volume_tracks_role(league_ds):
    f = player_features(league_ds, 2024)
    # Index 0-5 open the batting and never bowl; 6-10 bowl.
    assert f.loc["id_P_Player_0", "proj_bowl_balls"] == 0
    assert f.loc["id_P_Player_10", "proj_bowl_balls"] > f.loc["id_P_Player_10", "proj_bat_balls"]
    assert (f["seasons_since_last"] >= 0).all()


def test_auction_frame(auction_frame):
    newcomers = auction_frame[auction_frame["player_name"].str.startswith("Newcomer")]
    assert not newcomers["has_history"].any()
    assert newcomers["ipl_matches"].eq(0).all()
    regulars = auction_frame[~auction_frame["player_name"].str.startswith("Newcomer")]
    # 2021 auction uses 2019-2020 only; 2024 uses 2019-2023, so more matches behind it.
    m21 = regulars[regulars["auction_season"] == 2021]["ipl_matches"].sum()
    m24 = regulars[regulars["auction_season"] == 2024]["ipl_matches"].sum()
    assert 0 < m21 < m24


def test_replacement_and_rar(auction_frame):
    rep = replacement_level(auction_frame[auction_frame["has_history"]])
    assert set(rep) == {"batting", "bowling"}
    df = add_runs_above_replacement(auction_frame, rep)
    assert (df["rar"] >= 0).all()
    assert np.allclose(df["rar"], df["bat_rar"] + df["bowl_rar"])
    assert (df.loc[~df["has_history"], "rar"] == 0).all()


def test_ridge_recovers_coefficients():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 3))
    y = 2.0 + x @ np.array([1.5, -0.5, 0.0]) + rng.normal(scale=0.1, size=500)
    m = fit_ridge(x, y, lam=0.0)
    raw = m.coef / m.scale  # back to the original units
    assert np.allclose(raw, [1.5, -0.5, 0.0], atol=0.03)
    assert np.allclose(m.linear(x), y, atol=0.5)


def test_logistic_recovers_signs_and_probabilities():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(2000, 2))
    p = 1 / (1 + np.exp(-(0.5 + 2.0 * x[:, 0] - 1.0 * x[:, 1])))
    y = (rng.random(2000) < p).astype(float)
    m = fit_logistic(x, y, lam=0.0)
    raw = m.coef / m.scale
    assert raw[0] == pytest.approx(2.0, abs=0.3)
    assert raw[1] == pytest.approx(-1.0, abs=0.2)


def test_mixture_quantiles():
    base = np.array([1.0, 1.0, 2.0])
    mu = np.array([0.5, 0.5, 1.0])
    # No chance of a bidding war: every quantile is the base price.
    q = _mixture_quantile(0.9, base, np.zeros(3), mu, 0.5)
    assert np.allclose(q, base)
    # Certain bidding war: quantiles rise, never below base.
    p = np.ones(3)
    q10, q50, q90 = (_mixture_quantile(a, base, p, mu, 0.5) for a in (0.1, 0.5, 0.9))
    assert (q10 >= base).all() and (q10 < q50).all() and (q50 < q90).all()
    # Median is the base price while a bidding war is less likely than not.
    q = _mixture_quantile(0.5, base, np.array([0.3, 0.6, 0.49]), mu, 0.5)
    assert q[0] == base[0] and q[1] > base[1] and q[2] == base[2]


def test_model_predictions_are_coherent(auction_frame):
    train = auction_frame[auction_frame["auction_season"] < 2024]
    test = auction_frame[auction_frame["auction_season"] == 2024]
    model = ValuationModel.fit(train)
    p = model.predict(test)
    assert p["p_sold"].between(0, 1).all() and p["p_bidding_war"].between(0, 1).all()
    assert (p["expected_price_crore"] >= p["base_price_crore"]).all()
    assert (p["price_low_crore"] <= p["expected_price_crore"]).all()
    assert (p["expected_price_crore"] <= p["price_high_crore"]).all()
    # No IPL record, no fair value; with a record, fair value rises with RAR.
    assert p.loc[~p["has_history"], "fair_value_crore"].isna().all()
    hist = p[p["has_history"]].sort_values("rar")
    assert hist["fair_value_crore"].is_monotonic_increasing
    summary = model.summary()
    assert summary["train_seasons"] == [2021, 2022, 2023]
    assert set(summary["coefficients_standardised"]) == {"sold", "bidding_war", "log_premium"}
    ex = model.explain(test.head(2))
    assert len(ex) == 2 and ex[0]["factors"][0]["bidding_war_odds"] > 0


def test_model_needs_sold_and_unsold(auction_frame):
    with pytest.raises(ValueError, match="sold and unsold"):
        ValuationModel.fit(auction_frame[auction_frame["sold"]])


def test_backtest_is_walk_forward(auction_frame):
    preds, metrics = bt.backtest(auction_frame)
    assert sorted(preds["auction_season"].unique()) == [2022, 2023, 2024]
    assert (preds["train_through"] < preds["auction_season"]).all()
    assert set(metrics["method"]) == {"model", "tier", "base"}
    assert set(metrics["season"]) == {"2022", "2023", "2024", "all"}
    pooled = metrics[metrics["season"] == "all"].set_index("method")
    assert pooled.loc["model", "entries"] == len(preds)
    assert 0 <= pooled.loc["model", "auc_sold"] <= 1
    # The synthetic market rewards bowling skill, so the model should beat the base price.
    assert pooled.loc["model", "auc_sold"] > pooled.loc["base", "auc_sold"]


def test_report_views(league_ds, auction_frame):
    v = report.value_player(league_ds, "P Player_9", season=2024, frame=auction_frame)
    assert v["auction_season"] == 2024 and v["performance"]["has_ipl_record"]
    assert v["actual"]["status"] in ("sold", "unsold")
    assert v["valuation"]["fair_value_crore"] is not None
    assert len(v["price_drivers"]) == 6

    # Future auction: needs a base price, and shows no outcome.
    with pytest.raises(LookupError, match="base price"):
        report.value_player(league_ds, "P Player_9", season=2025, frame=auction_frame)
    w = report.value_player(league_ds, "P Player_9", season=2025, frame=auction_frame,
                            base_price=1.0, overseas=True)
    assert w["base_price_crore"] == 1.0 and w["is_overseas"] and "actual" not in w

    with pytest.raises(LookupError, match="ambiguous"):
        report.value_player(league_ds, "Player_1", season=2024, frame=auction_frame)
    with pytest.raises(ValueError, match="earlier auctions"):
        report.value_player(league_ds, "P Player_9", season=2021, frame=auction_frame)

    board = report.auction_board(league_ds, 2023, frame=auction_frame, sort="fair", top=5)
    assert len(board["players"]) == 5 and board["model"]["train_seasons"] == [2021, 2022]

    r = report.backtest_report(league_ds, frame=auction_frame)
    assert {m["method"] for m in r["metrics"]} == {"model", "tier", "base"}


def test_cli_end_to_end(data_dirs, league_ds, capsys):
    from auctioniq import config
    from auctioniq.cli import main
    from auctioniq.data import pipeline

    from synthetic import synthetic_auctions

    pipeline.save(league_ds)  # into the temporary PROCESSED_DIR
    auctions, links = synthetic_auctions()
    config.AUCTION_DIR.mkdir(parents=True)
    auctions.to_csv(config.AUCTION_DIR / "ipl_auction_outcomes.csv", index=False)
    links.to_csv(config.AUCTION_DIR / "player_links.csv", index=False)

    assert main(["value", "P Player_9", "--season", "2024"]) == 0
    assert "Expected price if sold" in capsys.readouterr().out
    assert main(["auction-board", "--season", "2024", "--top", "3"]) == 0
    assert main(["backtest"]) == 0
    assert (config.AUCTION_DIR / "backtest.csv").exists()
    assert main(["value", "Nobody Atall", "--season", "2024"]) == 1


def test_web_api(data_dirs, league_ds):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from auctioniq import config
    from auctioniq.data import pipeline
    from auctioniq.web.app import create_app

    from synthetic import synthetic_auctions

    pipeline.save(league_ds)
    auctions, links = synthetic_auctions()
    config.AUCTION_DIR.mkdir(parents=True)
    auctions.to_csv(config.AUCTION_DIR / "ipl_auction_outcomes.csv", index=False)
    links.to_csv(config.AUCTION_DIR / "player_links.csv", index=False)
    client = TestClient(create_app())

    assert "AuctionIQ" in client.get("/").text
    meta = client.get("/api/meta").json()
    assert meta["auction_seasons"] == [2021, 2022, 2023, 2024] and meta["next_auction"] == 2025
    names = [h["name"] for h in client.get("/api/players", params={"q": "Player_9"}).json()]
    assert "P Player_9" in names

    v = client.get("/api/value", params={"player": "P Player_9", "season": 2024}).json()
    assert v["valuation"]["p_sold"] is not None
    what_if = client.get("/api/value", params={"player": "P Player_9", "season": 2025,
                                               "base_price": 1.5, "overseas": True}).json()
    assert what_if["base_price_crore"] == 1.5 and what_if["is_overseas"]

    board = client.get("/api/auction-board", params={"season": 2023, "top": 5}).json()
    assert len(board["players"]) == 5
    assert client.get("/api/profile", params={"player": "P Player_10"}).json()["role"] == "bowler"
    lb = client.get("/api/leaderboard", params={"kind": "bowling", "min_balls": 30}).json()
    assert len(lb) > 0
    assert {m["method"] for m in client.get("/api/backtest").json()["metrics"]} == {
        "model", "tier", "base"}

    # Errors come back as HTTP errors with a message, not as server crashes.
    r = client.get("/api/value", params={"player": "Nobody Atall", "season": 2024})
    assert r.status_code == 404 and r.json()["detail"] == "No player matching 'Nobody Atall'"
    r = client.get("/api/value", params={"player": "P Player_9", "season": 2025})
    assert r.status_code == 404 and "base price" in r.json()["detail"]
    too_early = client.get("/api/value", params={"player": "P Player_9", "season": 2021})
    assert too_early.status_code == 400
    assert client.get("/api/auction-board", params={"season": 2030}).status_code == 404
    assert client.get("/api/leaderboard", params={"kind": "fielding"}).status_code == 422
