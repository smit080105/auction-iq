"""Fair value, sale probability and expected price, fitted on past auctions.

Three linked estimates, all in crore INR:

* **Fair value** – what the market typically pays for a player's projected on-field
  contribution, and nothing else: ``scale × (1 + runs above replacement) ** elasticity``,
  the median-price curve of earlier sold players with an IPL record (never below the
  auction's lowest base price). It is concave, like the market: the purse is capped, so
  twice the runs does not fetch twice the money. It ignores hype, age, nationality and
  scarcity on purpose, so its gap to the expected price shows how much those matter.
  Players with no IPL record have no fair value: there is no performance to price.
* **P(sold)** – logistic regression on base price, player attributes and performance.
* **Expected price if sold** – a two-part model, because about half of all sold players
  go for exactly their base price (one bid, no contest):

  1. ``P(bidding war)`` – logistic regression: does the price go above base?
  2. ``premium`` – ridge regression on ``log(price / base)`` for contested players.

  The point estimate is the median of that mixture (the base price itself when a contest
  is less likely than not), and the 80% interval its 10th and 90th percentiles.

All regressions are plain NumPy with standardised features and an L2 penalty, so the
fitted coefficients can be read and every prediction explained feature by feature.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd

from .. import config
from .features import add_runs_above_replacement, replacement_level

ROLES = ("Batter", "Bowler", "All-Rounder", "Wicketkeeper")
_NORMAL = NormalDist()

# Feature names in the design matrix, with a plain-English label for explanations.
FEATURES: dict[str, str] = {
    "log_base_price": "base price",
    "has_history": "has IPL record",
    "log_rar": "runs above replacement",
    "log_proj_bat_balls": "expected balls faced",
    "log_proj_bowl_balls": "expected balls bowled",
    "log_ipl_matches": "IPL matches played (partly an age proxy)",
    "played_last_season": "played last season",
    "is_overseas": "overseas player",
    "capped": "capped player",
    "mega_auction": "mega auction",
    "role_bowler": "role: bowler",
    "role_all_rounder": "role: all-rounder",
    "role_wicketkeeper": "role: wicketkeeper",
}


def design(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric model inputs for auction entries (see :data:`FEATURES`)."""
    hist = df["has_history"].astype(float)
    role = df["role"].fillna("")
    return pd.DataFrame({
        "log_base_price": np.log(df["base_price_crore"].clip(lower=0.05)),
        "has_history": hist,
        "log_rar": np.log1p(df["rar"]),
        "log_proj_bat_balls": np.log1p(df["proj_bat_balls"]),
        "log_proj_bowl_balls": np.log1p(df["proj_bowl_balls"]),
        "log_ipl_matches": np.log1p(df["ipl_matches"]),
        "played_last_season": (hist * (df["seasons_since_last"] == 0)).astype(float),
        "is_overseas": df["is_overseas"].astype(float),
        "capped": df["capped"].astype(float),
        "mega_auction": df["auction_season"].isin(config.MEGA_AUCTION_SEASONS).astype(float),
        "role_bowler": (role == "Bowler").astype(float),
        "role_all_rounder": (role == "All-Rounder").astype(float),
        "role_wicketkeeper": (role == "Wicketkeeper").astype(float),
    }, index=df.index)[list(FEATURES)]


@dataclass
class _Linear:
    """A fitted linear model on standardised inputs: ``y = b0 + Σ b_j (x_j − μ_j) / σ_j``."""

    mean: np.ndarray
    scale: np.ndarray
    intercept: float
    coef: np.ndarray

    def standardise(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.scale

    def linear(self, x: np.ndarray) -> np.ndarray:
        return self.intercept + self.standardise(x) @ self.coef

    def contributions(self, x: np.ndarray) -> np.ndarray:
        """Per-feature terms relative to an average training entry."""
        return self.standardise(x) * self.coef


def _standardiser(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    return mean, np.where(scale > 1e-9, scale, 1.0)


def fit_ridge(x: np.ndarray, y: np.ndarray, lam: float) -> _Linear:
    """Least squares with an L2 penalty on standardised coefficients (not the intercept)."""
    mean, scale = _standardiser(x)
    z = (x - mean) / scale
    coef = np.linalg.solve(z.T @ z + lam * np.eye(z.shape[1]), z.T @ (y - y.mean()))
    return _Linear(mean, scale, float(y.mean()), coef)


def fit_logistic(x: np.ndarray, y: np.ndarray, lam: float, iters: int = 100) -> _Linear:
    """L2-penalised logistic regression by Newton's method (IRLS)."""
    mean, scale = _standardiser(x)
    z = np.column_stack([np.ones(len(x)), (x - mean) / scale])
    beta = np.zeros(z.shape[1])
    penalty = lam * np.eye(z.shape[1])
    penalty[0, 0] = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(z @ beta)))
        grad = z.T @ (p - y) + penalty @ beta
        hess = (z * (p * (1 - p))[:, None]).T @ z + penalty
        step = np.linalg.solve(hess, grad)
        beta -= step
        if np.abs(step).max() < 1e-8:
            break
    return _Linear(mean, scale, float(beta[0]), beta[1:])


def _residual_sd(resid: np.ndarray, n_params: int) -> float:
    dof = len(resid) - n_params
    return float(np.sqrt((resid**2).sum() / dof)) if dof > 0 else float(resid.std())


def _mixture_quantile(q: float, base: np.ndarray, p_war: np.ndarray, mu: np.ndarray,
                      sd: float) -> np.ndarray:
    """Quantile of: price = base with prob 1 − p_war, else base × lognormal(mu, sd) ≥ base.

    The contested part is a log-normal premium truncated at zero (a contested sale is
    never below base), so its quantiles are taken from the truncated distribution.
    """
    p_base = 1.0 - p_war
    out = base.copy()
    above = q > p_base
    if above.any():
        # Conditional quantile within the contested part, then within the truncated normal.
        cond = (q - p_base[above]) / p_war[above]
        lo = np.array([_NORMAL.cdf(-m / sd) for m in mu[above]])  # mass below log-premium 0
        target = np.clip(lo + cond * (1.0 - lo), 1e-9, 1 - 1e-9)
        z = np.array([_NORMAL.inv_cdf(t) for t in target])
        out[above] = base[above] * np.exp(np.maximum(0.0, mu[above] + sd * z))
    return out


@dataclass
class ValuationModel:
    """Everything fitted from a set of past auctions; apply with :meth:`predict`."""

    train_seasons: list[int]
    replacement: dict[str, float]
    fair_value_scale: float
    fair_value_elasticity: float
    sold: _Linear
    contested: _Linear
    premium: _Linear
    log_premium_sd: float
    n_train: dict[str, int] = field(default_factory=dict)

    @classmethod
    def fit(cls, frame: pd.DataFrame, lam: float | None = None) -> ValuationModel:
        """Fit on auction entries from :func:`~.features.auction_frame`."""
        if frame.empty:
            raise ValueError("No auction entries to fit on.")
        lam = config.RIDGE_PENALTY if lam is None else lam
        replacement = replacement_level(frame[frame["has_history"]])
        df = add_runs_above_replacement(frame, replacement)
        x = design(df).to_numpy(float)

        sold_mask = df["sold"].to_numpy()
        if sold_mask.all() or not sold_mask.any():
            raise ValueError("Training auctions need both sold and unsold players.")
        sold = fit_logistic(x, sold_mask.astype(float), lam)

        ratio = (df["sold_price_crore"] / df["base_price_crore"]).to_numpy(float)
        war_mask = sold_mask & (ratio > 1.0 + 1e-6)
        if not war_mask.any() or war_mask.sum() == sold_mask.sum():
            raise ValueError("Training auctions need sales both at and above base price.")
        contested = fit_logistic(x[sold_mask], war_mask[sold_mask].astype(float), lam)
        y_premium = np.log(ratio[war_mask])
        premium = fit_ridge(x[war_mask], y_premium, lam)
        resid = y_premium - premium.linear(x[war_mask])

        # Fair-value curve: log(price) = log(scale) + elasticity × log(1 + RAR), fitted on
        # sold players with an IPL record.
        perf = df[sold_mask & df["has_history"].to_numpy()]
        lx = np.log1p(perf["rar"].to_numpy(float))
        ly = np.log(perf["sold_price_crore"].to_numpy(float))
        if len(perf) >= 10 and lx.var() > 0:
            elasticity, log_scale = (float(v) for v in np.polyfit(lx, ly, 1))
        else:
            elasticity, log_scale = 0.0, float(np.median(ly)) if len(ly) else 0.0
        return cls(
            train_seasons=sorted(int(s) for s in df["auction_season"].unique()),
            replacement=replacement,
            fair_value_scale=round(float(np.exp(log_scale)), 4),
            fair_value_elasticity=round(max(elasticity, 0.0), 4),
            sold=sold,
            contested=contested,
            premium=premium,
            log_premium_sd=_residual_sd(resid, n_params=x.shape[1] + 1),
            n_train={"entries": int(len(df)), "sold": int(sold_mask.sum()),
                     "sold_above_base": int(war_mask.sum())},
        )

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Add fair value, P(sold), P(bidding war) and expected price columns."""
        df = add_runs_above_replacement(frame, self.replacement)
        x = design(df).to_numpy(float)
        base = df["base_price_crore"].to_numpy(float)
        p_war = _sigmoid(self.contested.linear(x))
        mu = self.premium.linear(x)
        sd = self.log_premium_sd
        out = df.copy()
        # Floor: the lowest base price in that auction (what a replacement player costs).
        floor = df.groupby("auction_season")["base_price_crore"].transform("min")
        fair = np.maximum(
            floor, self.fair_value_scale * np.power(1.0 + df["rar"], self.fair_value_elasticity)
        )
        out["fair_value_crore"] = fair.where(df["has_history"]).round(2)
        out["p_sold"] = _sigmoid(self.sold.linear(x)).round(3)
        out["p_bidding_war"] = p_war.round(3)
        out["expected_price_crore"] = _mixture_quantile(0.5, base, p_war, mu, sd).round(2)
        out["price_low_crore"] = _mixture_quantile(0.1, base, p_war, mu, sd).round(2)
        out["price_high_crore"] = _mixture_quantile(0.9, base, p_war, mu, sd).round(2)
        out["value_gap_crore"] = (out["fair_value_crore"] - out["expected_price_crore"]).round(2)
        return out

    def explain(self, frame: pd.DataFrame) -> list[dict[str, Any]]:
        """Per-entry breakdown: how each feature moves the price, relative to an average
        training entry.

        * ``bidding_war_odds`` – multiplies the odds of a price above base (2 = twice the odds)
        * ``premium_factor`` – multiplies the price above base, if contested (1.5 = 50% more)

        Sorted by combined size of effect.
        """
        df = add_runs_above_replacement(frame, self.replacement)
        x = design(df)
        xs = x.to_numpy(float)
        odds = self.contested.contributions(xs)
        prem = self.premium.contributions(xs)
        out = []
        for i in range(len(df)):
            rows = [
                {"feature": FEATURES[name], "value": round(float(x.iloc[i][name]), 3),
                 "bidding_war_odds": round(float(np.exp(o)), 3),
                 "premium_factor": round(float(np.exp(p)), 3)}
                for name, o, p in zip(x.columns, odds[i], prem[i], strict=True)
            ]
            rows.sort(key=lambda r: -(abs(np.log(r["bidding_war_odds"]))
                                      + abs(np.log(r["premium_factor"]))))
            out.append({
                "average_p_bidding_war": round(float(_sigmoid(self.contested.intercept)), 3),
                "average_premium": round(float(np.exp(self.premium.intercept)), 2),
                "factors": rows,
            })
        return out

    def summary(self) -> dict[str, Any]:
        """JSON-ready description of what was fitted."""
        def coefs(model: _Linear) -> dict[str, float]:
            return {FEATURES[n]: round(float(c), 3)
                    for n, c in zip(FEATURES, model.coef, strict=True)}

        return {
            "train_seasons": self.train_seasons,
            "n_train": self.n_train,
            "replacement_raa_per_100": self.replacement,
            "fair_value_curve": {"scale_crore": self.fair_value_scale,
                                 "elasticity": self.fair_value_elasticity},
            "log_premium_sd": round(self.log_premium_sd, 3),
            "coefficients_standardised": {
                "sold": coefs(self.sold),
                "bidding_war": coefs(self.contested),
                "log_premium": coefs(self.premium),
            },
        }


def _sigmoid(v: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-v))
