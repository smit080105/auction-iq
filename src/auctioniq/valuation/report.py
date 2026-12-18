"""JSON-ready valuation views: one player, a whole auction, and the backtest.

Like ``stats.profile``, these are the functions the Phase 3 agent will call as tools, so
they return plain dicts and lists with no NaN. Every valuation for auction season *S* is
made by a model fitted on auctions before *S* and features from seasons before *S*.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .. import config
from ..data import linking
from ..data.pipeline import Dataset
from ..stats.profile import _clean, infer_role, resolve_player
from .backtest import backtest
from .features import auction_frame, player_features
from .model import ValuationModel

AUCTIONS_CSV = "ipl_auction_outcomes.csv"
ROLE_NAMES = {"batter": "Batter", "bowler": "Bowler", "all-rounder": "All-Rounder",
              "wicketkeeper": "Wicketkeeper"}


def load_frame(ds: Dataset, auction_dir: Path | None = None) -> pd.DataFrame:
    """Auction outcomes + Cricsheet links + pre-auction features (builds links if needed)."""
    base = auction_dir or config.AUCTION_DIR
    path = base / AUCTIONS_CSV
    if not path.exists():
        raise FileNotFoundError(f"No auction data at {path}. Run `auctioniq auction-data` first.")
    auctions = pd.read_csv(path, dtype={"source_player_id": str})
    links_path = base / "player_links.csv"
    links = (linking.load_links(links_path) if links_path.exists()
             else linking.build_links(ds, path, links_path))
    return auction_frame(ds, auctions, links)


def _fit_before(frame: pd.DataFrame, season: int) -> ValuationModel:
    train = frame[frame["auction_season"] < season]
    if train["auction_season"].nunique() == 0:
        first = int(frame["auction_season"].min())
        raise ValueError(f"No earlier auctions to learn from; the first one is {first}.")
    return ValuationModel.fit(train)


def _entry(row: pd.Series, explanation: dict[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "player": row["player_name"],
        "cricsheet_id": row.get("cricsheet_id"),
        "auction_season": int(row["auction_season"]),
        "role": row.get("role") or None,
        "is_overseas": bool(row["is_overseas"]),
        "capped": bool(row["capped"]),
        "base_price_crore": row["base_price_crore"],
        "performance": {
            "has_ipl_record": bool(row["has_history"]),
            "ipl_matches_before": int(row["ipl_matches"]),
            "batting_raa_per_100": row["bat_raa_per_100"] if row["has_history"] else None,
            "bowling_raa_per_100": row["bowl_raa_per_100"] if row["has_history"] else None,
            "expected_balls_faced": round(float(row["proj_bat_balls"]), 1),
            "expected_balls_bowled": round(float(row["proj_bowl_balls"]), 1),
            "runs_above_replacement": row["rar"],
        },
        "valuation": {
            "fair_value_crore": row["fair_value_crore"],
            "p_sold": row["p_sold"],
            "p_bidding_war_if_sold": row["p_bidding_war"],
            "expected_price_if_sold_crore": row["expected_price_crore"],
            "price_range_80pct_crore": [row["price_low_crore"], row["price_high_crore"]],
            "fair_value_minus_expected_crore": row["value_gap_crore"],
        },
    }
    if "status" in row and isinstance(row["status"], str):
        out["actual"] = {
            "status": row["status"],
            "price_crore": row["sold_price_crore"] if row["status"] == "sold" else None,
            "team": row.get("team") or None,
        }
    if explanation is not None:
        out["price_drivers"] = explanation["factors"][:6]
        out["average_entry"] = {
            "p_bidding_war": explanation["average_p_bidding_war"],
            "premium_if_contested": explanation["average_premium"],
        }
    return {k: _clean_nested(v) for k, v in out.items()}


def _clean_nested(v: Any) -> Any:
    if isinstance(v, dict):
        return {k: _clean_nested(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_clean_nested(x) for x in v]
    return _clean(v)


def value_player(
    ds: Dataset,
    query: str,
    season: int | None = None,
    frame: pd.DataFrame | None = None,
    base_price: float | None = None,
    overseas: bool | None = None,
    capped: bool | None = None,
    role: str | None = None,
) -> dict[str, Any]:
    """Value one player for one auction.

    If the player is in that auction's official list, its attributes are used and the
    actual outcome is shown next to the prediction. Otherwise (e.g. a future auction) the
    player is looked up in the ball-by-ball data and ``base_price`` must be given.
    """
    frame = load_frame(ds) if frame is None else frame
    q = query.strip().lower()
    names = frame["player_name"].str.lower()
    hits = frame[(names == q) | (frame["cricsheet_id"] == query)]
    if hits.empty:
        hits = frame[names.str.contains(q, regex=False)]
    if hits["source_player_id"].nunique() > 1 and hits["player_name"].str.lower().nunique() > 1:
        opts = ", ".join(sorted(hits["player_name"].unique())[:10])
        raise LookupError(f"{query!r} is ambiguous; did you mean one of: {opts}")

    if season is None:
        season = int(hits["auction_season"].max()) if not hits.empty else (
            int(frame["auction_season"].max()) + 1)
    entry = hits[hits["auction_season"] == season]

    if entry.empty or any(v is not None for v in (base_price, overseas, capped, role)):
        entry = _hypothetical_entry(ds, query, season, entry, base_price, overseas, capped, role)
    model = _fit_before(frame, season)
    pred = model.predict(entry)
    return _entry(pred.iloc[0], model.explain(entry)[0])


def _hypothetical_entry(ds, query, season, listed, base_price, overseas, capped, role):
    if not listed.empty:
        row = listed.iloc[[0]].copy()
    else:
        p = resolve_player(ds, query)  # raises if the name isn't in the match data either
        if base_price is None:
            raise LookupError(
                f"{p['name']} is not in the {season} auction list; pass a base price to "
                f"value them hypothetically."
            )
        row = pd.DataFrame([{
            "auction_season": season, "player_name": p["name"], "status": None,
            "base_price_crore": base_price, "sold_price_crore": None, "team": None,
            "role": None, "is_overseas": False, "capped": False,
            "source_player_id": None, "cricsheet_id": p["player_id"],
        }])
        feats = player_features(ds, min(season - 1, ds.seasons[-1]))
        row = row.join(feats, on="cricsheet_id")
        row["has_history"] = row["ipl_matches"].notna()
        row = row.fillna({c: 0 for c in feats.columns})
        inferred = infer_role(int(row["proj_bat_balls"].iloc[0] * 10),
                              int(row["proj_bowl_balls"].iloc[0] * 10), 10)
        row["role"] = ROLE_NAMES.get(inferred, "Batter")
    if base_price is not None:
        row["base_price_crore"] = base_price
    if overseas is not None:
        row["is_overseas"] = overseas
    if capped is not None:
        row["capped"] = capped
    if role is not None:
        row["role"] = ROLE_NAMES.get(role.lower(), role)
    if base_price is not None or listed.empty:
        row["status"] = None  # a what-if: don't show the real outcome as if it matched
    row["sold"] = False
    return row


def auction_board(
    ds: Dataset,
    season: int,
    frame: pd.DataFrame | None = None,
    sort: str = "expected",
    top: int | None = 25,
    sold_only: bool = False,
) -> dict[str, Any]:
    """Predictions for every player in one auction, next to what actually happened."""
    frame = load_frame(ds) if frame is None else frame
    entries = frame[frame["auction_season"] == season]
    if entries.empty:
        raise LookupError(f"No auction list for {season}.")
    model = _fit_before(frame, season)
    pred = model.predict(entries)
    if sold_only:
        pred = pred[pred["sold"]]
    key = {"expected": "expected_price_crore", "fair": "fair_value_crore",
           "gap": "value_gap_crore", "actual": "sold_price_crore", "p_sold": "p_sold"}
    if sort not in key:
        raise ValueError(f"Unknown sort {sort!r}; choose from {sorted(key)}")
    pred = pred.sort_values(key[sort], ascending=False, na_position="last")
    if top:
        pred = pred.head(top)
    cols = ["player_name", "role", "is_overseas", "base_price_crore", "rar",
            "fair_value_crore", "p_sold", "p_bidding_war", "expected_price_crore", "status",
            "sold_price_crore", "team"]
    rows = [{k: _clean(v) for k, v in r.items()} for r in pred[cols].to_dict("records")]
    return {"season": season, "model": model.summary(), "players": rows}


def backtest_report(
    ds: Dataset, frame: pd.DataFrame | None = None, out: Path | None = None
) -> dict[str, Any]:
    """Run the walk-forward backtest; optionally save every prediction to ``out`` (CSV)."""
    frame = load_frame(ds) if frame is None else frame
    predictions, metrics = backtest(frame)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        keep = ["auction_season", "player_name", "cricsheet_id", "role", "is_overseas",
                "capped", "base_price_crore", "has_history", "rar", "status",
                "sold_price_crore", "team", "fair_value_crore", "p_sold", "p_bidding_war",
                "expected_price_crore", "price_low_crore", "price_high_crore",
                "price_tier", "p_sold_tier", "train_through"]
        predictions[keep].to_csv(out, index=False)
    records = [{k: _clean(v) for k, v in r.items()} for r in metrics.to_dict("records")]
    return {"metrics": records}
