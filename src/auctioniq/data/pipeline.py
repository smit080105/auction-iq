"""Build processed Parquet tables from raw Cricsheet JSON, and load them back."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .. import config
from .parse import parse_files

log = logging.getLogger(__name__)

TABLES = ("matches", "deliveries", "dismissals", "appearances", "players")


@dataclass
class Dataset:
    """All processed tables for one league."""

    league: str
    matches: pd.DataFrame
    deliveries: pd.DataFrame
    dismissals: pd.DataFrame
    appearances: pd.DataFrame
    players: pd.DataFrame

    @property
    def seasons(self) -> list[int]:
        return sorted(self.matches["season"].unique().tolist())

    def find_player(self, query: str) -> pd.DataFrame:
        """Case-insensitive name search; returns matching rows from ``players``."""
        q = query.strip().lower()
        exact = self.players[self.players["name"].str.lower() == q]
        if not exact.empty:
            return exact
        mask = self.players["name"].str.lower().str.contains(q, regex=False)
        return self.players[mask]


def build(league: str, raw_root: Path | None = None, out_root: Path | None = None) -> Dataset:
    raw = (raw_root or config.RAW_DIR) / league
    files = list(raw.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No JSON files in {raw}. Run `auctioniq download {league}` first.")
    parsed = parse_files(files, league)
    log.info("Parsed %d matches", len(parsed))

    matches = pd.DataFrame([p.match for p in parsed]).sort_values(["date", "match_id"])
    deliveries = pd.DataFrame([d for p in parsed for d in p.deliveries])
    dismissals = pd.DataFrame([d for p in parsed for d in p.dismissals])
    appearances = pd.DataFrame([a for p in parsed for a in p.appearances])

    # Player directory: most recent name used for each ID, plus first/last season seen.
    app = appearances.merge(matches[["match_id", "date", "season"]], on="match_id")
    app = app.sort_values("date")
    players = (
        app.groupby("player_id")
        .agg(
            name=("player", "last"),
            last_team=("team", "last"),
            first_season=("season", "min"),
            last_season=("season", "max"),
            matches=("match_id", "nunique"),
        )
        .reset_index()
    )

    ds = Dataset(league, matches, deliveries, dismissals, appearances, players)
    save(ds, out_root)
    return ds


def save(ds: Dataset, out_root: Path | None = None) -> Path:
    out = (out_root or config.PROCESSED_DIR) / ds.league
    out.mkdir(parents=True, exist_ok=True)
    for name in TABLES:
        getattr(ds, name).to_parquet(out / f"{name}.parquet", index=False)
    log.info("Wrote processed tables to %s", out)
    return out


def load(league: str, root: Path | None = None) -> Dataset:
    base = (root or config.PROCESSED_DIR) / league
    if not (base / "deliveries.parquet").exists():
        raise FileNotFoundError(f"No processed data in {base}. Run `auctioniq build {league}`.")
    tables = {name: pd.read_parquet(base / f"{name}.parquet") for name in TABLES}
    return Dataset(league=league, **tables)
