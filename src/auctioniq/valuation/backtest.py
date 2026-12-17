"""Walk-forward backtest: for each auction, fit on earlier auctions only and predict it.

Features are always built from seasons before the auction being predicted, and the model
(replacement level, market rate, regressions) from earlier auctions only, so every number
here is a genuine out-of-sample prediction.

Two baselines show whether the model adds anything:

* ``base`` – the price is the base price; P(sold) is the earlier sale rate at that base price.
* ``tier`` – the median price/base ratio and the sale rate of earlier players in the same
  base-price tier and overseas/Indian group.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .model import ValuationModel

TIER_EDGES = (0, 0.3, 0.75, 1.5, np.inf)  # base price tiers in crore


def _tier(df: pd.DataFrame) -> pd.Series:
    return pd.cut(df["base_price_crore"], TIER_EDGES, right=False, labels=False).astype(int)


def _baselines(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    train = train.assign(tier=_tier(train), ratio=train["sold_price_crore"]
                         / train["base_price_crore"])
    test = test.assign(tier=_tier(test))
    overall_rate = train["sold"].mean()
    out = pd.DataFrame(index=test.index)

    rate_by_base = train.groupby("base_price_crore")["sold"].mean()
    out["p_sold_base"] = test["base_price_crore"].map(rate_by_base).fillna(overall_rate)
    out["price_base"] = test["base_price_crore"]

    keys = ["tier", "is_overseas"]
    rate = train.groupby(keys)["sold"].mean()
    ratio = train[train["sold"]].groupby(keys)["ratio"].median()
    idx = pd.MultiIndex.from_frame(test[keys])
    out["p_sold_tier"] = rate.reindex(idx).to_numpy()
    out["p_sold_tier"] = out["p_sold_tier"].fillna(overall_rate)
    r = ratio.reindex(idx).to_numpy()
    out["price_tier"] = test["base_price_crore"].to_numpy() * np.where(np.isnan(r), 1.0, r)
    return out


def _auc(score: np.ndarray, label: np.ndarray) -> float:
    pos, neg = label.sum(), (~label).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = pd.Series(score).rank().to_numpy()
    return float((ranks[label].sum() - pos * (pos + 1) / 2) / (pos * neg))


def _metrics(df: pd.DataFrame, price_col: str, p_col: str) -> dict[str, float]:
    sold = df[df["sold"]]
    actual = sold["sold_price_crore"].to_numpy(float)
    pred = sold[price_col].to_numpy(float)
    label = df["sold"].to_numpy(bool)
    p = df[p_col].to_numpy(float)
    return {
        "mae_crore": float(np.mean(np.abs(pred - actual))),
        "median_abs_pct_error": float(np.median(np.abs(pred - actual) / actual) * 100),
        "log_rmse": float(np.sqrt(np.mean((np.log(pred) - np.log(actual)) ** 2))),
        "spearman": float(pd.Series(pred).corr(pd.Series(actual), method="spearman")),
        "within_2x_pct": float(np.mean(np.abs(np.log(pred / actual)) <= np.log(2)) * 100),
        "auc_sold": _auc(p, label),
        "brier_sold": float(np.mean((p - label) ** 2)),
    }


def backtest(
    frame: pd.DataFrame,
    seasons: Sequence[int] | None = None,
    lam: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(predictions, metrics)``.

    ``predictions`` has one row per auction entry in the tested seasons, with the model's
    and the baselines' predictions. ``metrics`` has one row per (season, method) plus an
    ``all`` row per method pooled over every tested season.
    """
    all_seasons = sorted(int(s) for s in frame["auction_season"].unique())
    test_seasons = [s for s in (seasons or all_seasons[1:]) if s > all_seasons[0]]
    if not test_seasons:
        raise ValueError("Need at least two auction seasons to backtest.")

    preds = []
    for season in test_seasons:
        train = frame[frame["auction_season"] < season]
        test = frame[frame["auction_season"] == season]
        if test.empty:
            continue
        model = ValuationModel.fit(train, lam=lam)
        p = model.predict(test)
        p = p.join(_baselines(train, test))
        p["price_model"] = p["expected_price_crore"]
        p["p_sold_model"] = p["p_sold"]
        p["train_through"] = max(model.train_seasons)
        preds.append(p)
    predictions = pd.concat(preds, ignore_index=True)

    rows = []
    for method in ("model", "tier", "base"):
        for season, g in [*predictions.groupby("auction_season"), ("all", predictions)]:
            m = _metrics(g, f"price_{method}", f"p_sold_{method}")
            if method == "model":
                # Does performance-only fair value rank sold players like the market did?
                perf = g[g["sold"] & g["has_history"]]
                m["fair_value_spearman"] = float(
                    perf["fair_value_crore"].corr(perf["sold_price_crore"], method="spearman")
                )
            rows.append({"season": str(season), "method": method,
                         "entries": int(len(g)), "sold": int(g["sold"].sum()), **m})
    metrics = pd.DataFrame(rows)
    num = metrics.select_dtypes("number").columns
    metrics[num] = metrics[num].round(3)
    return predictions, metrics
