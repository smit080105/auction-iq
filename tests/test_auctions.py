import pytest

from auctioniq.data.auctions import _normalize_players, download_auction_history


def test_normalize_sold_and_unsold_auction_players():
    source = "https://example.test/auction/2025/sold"
    sold = _normalize_players(
        2025,
        "sold",
        [
            {
                "id": 123,
                "displayName": "  A   Player ",
                "status": "sold",
                "basePrice": 0.5,
                "winningBid": 2.25,
                "soldTeam": {"name": "Team A"},
                "role": "Batter",
                "nationality": "India",
                "isOverseas": False,
                "capped": True,
                "rtmUsed": False,
            }
        ],
        source,
    )
    unsold = _normalize_players(
        2025,
        "unsold",
        [
            {
                "id": "456",
                "displayName": "B Player",
                "status": "unsold",
                "basePrice": 0.2,
                "winningBid": None,
            }
        ],
        source,
    )

    assert sold[0]["player_name"] == "A Player"
    assert sold[0]["sold_price_crore"] == 2.25
    assert sold[0]["team"] == "Team A"
    assert sold[0]["source_player_id"] == "123"
    assert unsold[0]["sold_price_crore"] is None
    assert unsold[0]["team"] == ""


@pytest.mark.parametrize(
    ("start_season", "end_season"),
    [(2020, 2021), (2021, 2028), (2022, 2021)],
)
def test_download_rejects_unsupported_or_reversed_seasons(start_season, end_season):
    with pytest.raises(ValueError):
        download_auction_history(start_season=start_season, end_season=end_season)


def test_normalize_rejects_status_and_bid_inconsistencies():
    with pytest.raises(ValueError, match="Unexpected status"):
        _normalize_players(
            2025,
            "sold",
            [{"id": 1, "displayName": "A Player", "status": "unsold", "basePrice": 0.2}],
            "https://example.test/auction/2025/sold",
        )

    with pytest.raises(ValueError, match="Unsold player"):
        _normalize_players(
            2025,
            "unsold",
            [
                {
                    "id": 1,
                    "displayName": "A Player",
                    "status": "unsold",
                    "basePrice": 0.2,
                    "winningBid": 0.2,
                }
            ],
            "https://example.test/auction/2025/unsold",
        )
