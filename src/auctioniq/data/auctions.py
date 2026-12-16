"""Download and normalize official IPL auction outcomes."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from .. import config

log = logging.getLogger(__name__)

FIRST_OFFICIAL_SEASON = 2021
LATEST_OFFICIAL_SEASON = 2027
AUCTION_API = "https://www.iplt20.com/api/bff/auction/{season}/{outcome}"
OUTCOME_STATUSES = ("sold", "unsold")
AUCTION_COLUMNS = (
    "auction_season",
    "player_name",
    "status",
    "base_price_crore",
    "sold_price_crore",
    "team",
    "role",
    "nationality",
    "is_overseas",
    "capped",
    "rtm_used",
    "source_player_id",
    "source_url",
)


class AuctionDataError(RuntimeError):
    """Raised when the official auction archive cannot provide valid records."""


def _normalize_players(
    season: int, outcome: str, players: list[dict[str, Any]], source_url: str
) -> list[dict[str, Any]]:
    if outcome not in OUTCOME_STATUSES:
        raise ValueError(f"Unknown auction outcome {outcome!r}")
    rows = []
    seen_ids: set[str] = set()
    for player in players:
        name = player.get("displayName")
        player_id = player.get("id")
        base_price = player.get("basePrice")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Missing player name in {source_url}")
        if player_id is None or not str(player_id):
            raise ValueError(f"Missing player ID for {name!r} in {source_url}")
        player_id = str(player_id)
        if player_id in seen_ids:
            raise ValueError(f"Duplicate player ID {player_id!r} in {source_url}")
        seen_ids.add(player_id)
        if player.get("status") != outcome:
            raise ValueError(f"Unexpected status for {name!r} in {source_url}")
        if not isinstance(base_price, (int, float)) or isinstance(base_price, bool):
            raise ValueError(f"Missing base price for {name!r} in {source_url}")
        if base_price < 0:
            raise ValueError(f"Invalid base price for {name!r} in {source_url}")

        winning_bid = player.get("winningBid")
        sold_team = player.get("soldTeam") or player.get("team")
        if outcome == "sold":
            if (
                not isinstance(winning_bid, (int, float))
                or isinstance(winning_bid, bool)
                or winning_bid < 0
                or not isinstance(sold_team, dict)
                or not sold_team.get("name")
            ):
                raise ValueError(f"Incomplete sale details for {name!r} in {source_url}")
        elif winning_bid is not None:
            raise ValueError(f"Unsold player {name!r} has a winning bid in {source_url}")

        rows.append(
            {
                "auction_season": season,
                "player_name": " ".join(name.split()),
                "status": outcome,
                "base_price_crore": float(base_price),
                "sold_price_crore": float(winning_bid) if winning_bid is not None else None,
                "team": sold_team.get("name", "") if sold_team else "",
                "role": player.get("role") or "",
                "nationality": player.get("nationality") or "",
                "is_overseas": player.get("isOverseas"),
                "capped": player.get("capped"),
                "rtm_used": player.get("rtmUsed"),
                "source_player_id": player_id,
                "source_url": source_url,
            }
        )
    return rows


def _fetch_outcome(
    client: httpx.Client, season: int, outcome: str
) -> list[dict[str, Any]]:
    url = AUCTION_API.format(season=season, outcome=outcome)
    try:
        response = client.get(url)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise AuctionDataError(f"Could not download auction records from {url}: {exc}") from exc

    try:
        payload = response.json()
    except ValueError as exc:
        raise AuctionDataError(f"Invalid JSON returned by {url}") from exc
    data = payload.get("data") if isinstance(payload, dict) else None
    if (
        not isinstance(data, dict)
        or data.get("seasonYear") != season
        or data.get("auctionStatus") != "completed"
        or not isinstance(data.get("players"), list)
    ):
        raise AuctionDataError(f"Missing completed-auction data for {season} at {url}")
    return _normalize_players(season, outcome, data["players"], url)


def download_auction_history(
    start_season: int = FIRST_OFFICIAL_SEASON,
    end_season: int = LATEST_OFFICIAL_SEASON,
    dest: Path | None = None,
    timeout: float = 30.0,
) -> tuple[Path, int]:
    """Fetch sold and unsold IPL auction records and save a local CSV snapshot.

    The official archive available to this pipeline begins in 2021. Prices are in
    crore INR; retentions are not auction outcomes and are not included.
    """
    if start_season < FIRST_OFFICIAL_SEASON or end_season > LATEST_OFFICIAL_SEASON:
        raise ValueError(
            f"Official IPL auction data is available here for "
            f"{FIRST_OFFICIAL_SEASON}–{LATEST_OFFICIAL_SEASON} only."
        )
    if start_season > end_season:
        raise ValueError("The start season must be less than or equal to the end season.")

    rows: list[dict[str, Any]] = []
    with httpx.Client(follow_redirects=True, timeout=timeout) as client:
        for season in range(start_season, end_season + 1):
            for outcome in OUTCOME_STATUSES:
                rows.extend(_fetch_outcome(client, season, outcome))

    frame = pd.DataFrame(rows, columns=AUCTION_COLUMNS)
    if frame.empty:
        raise AuctionDataError(
            f"No auction records returned for seasons {start_season}–{end_season}."
        )
    if frame.duplicated(["auction_season", "source_player_id"]).any():
        raise AuctionDataError("A player ID appeared more than once in an auction season.")
    frame = frame.sort_values(
        ["auction_season", "status", "player_name"], kind="stable"
    ).reset_index(drop=True)

    out = dest or config.AUCTION_DIR / "ipl_auction_outcomes.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    log.info("Saved %d auction outcomes to %s", len(frame), out)
    return out, len(frame)
