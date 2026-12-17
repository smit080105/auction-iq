"""Linking auction-list names to Cricsheet IDs: each rule, its safeguards, and overrides."""

import pandas as pd
import pytest

from auctioniq.data import linking
from auctioniq.data.pipeline import Dataset

PLAYERS = [
    # player_id, name, first_season, last_season
    ("dc", "DL Chahar", 2016, 2026),
    ("rs", "RG Sharma", 2008, 2026),
    ("rsh", "R Sharma", 2010, 2014),
    ("jo", "J Overton", 2025, 2026),
    ("cv", "CV Varun", 2019, 2026),
    ("tv", "Tilak Varma", 2022, 2026),
    ("mu", "Mujeeb Ur Rahman", 2018, 2025),
    ("ms", "Mohammed Siraj", 2017, 2026),
    ("sy", "SA Yadav", 2012, 2026),
    ("ka", "K Ahmed", 2015, 2018),
    ("kb", "KB Ahmed", 2016, 2019),
]
REGISTER = [
    ("rs", "Rohit Sharma"),
    ("jo", "Craig Overton"),  # a real register mistake: Craig is a different player
    ("cv", "Varun Chakravarthy"),
    ("ms", "Mohammed Siraj"),
]


@pytest.fixture
def ds():
    players = pd.DataFrame(PLAYERS, columns=["player_id", "name", "first_season", "last_season"])
    empty = pd.DataFrame()
    return Dataset("ipl", empty, empty, empty, empty, players)


@pytest.fixture
def register():
    return pd.DataFrame(REGISTER, columns=["identifier", "name"])


def _link(ds, register, names, season=2025, overrides=None):
    auctions = pd.DataFrame({
        "auction_season": season,
        "source_player_id": [str(i) for i in range(len(names))],
        "player_name": names,
    })
    out = linking.link_players(auctions, ds, register, overrides)
    return {
        r.player_name: (None if pd.isna(r.cricsheet_id) else r.cricsheet_id, r.link_method)
        for r in out.itertuples(index=False)
    }


def test_normalise_handles_punctuation_accents_and_spelling():
    assert linking.normalise("N. Tilak  Varma") == ["n", "tilak", "varma"]
    assert linking.normalise("Mohd. Siraj") == ["mohammad", "siraj"]
    assert linking.normalise("Mohammed Siraj") == ["mohammad", "siraj"]
    assert linking.normalise("Jake Fraser-McGurk") == ["jake", "fraser", "mcgurk"]
    assert linking.normalise("José Buttler") == ["jose", "buttler"]


def test_rules(ds, register):
    got = _link(ds, register, [
        "Deepak Chahar",        # initials + surname
        "Varun Chakaravarthy",  # reversed: Cricsheet uses the given name as surname
        "N. Tilak Varma",       # leading initial dropped
        "Mujeeb Rahman",        # particle "ur" dropped
        "Mohammad Siraj",       # spelling variant
        "Unknown Debutant",
    ])
    assert got["Deepak Chahar"] == ("dc", "initials")
    assert got["Varun Chakaravarthy"] == ("cv", "reversed")
    assert got["N. Tilak Varma"] == ("tv", "alias_variant")
    assert got["Mujeeb Rahman"] == ("mu", "alias_variant")
    assert got["Mohammad Siraj"] == ("ms", "alias")
    assert got["Unknown Debutant"] == (None, "no_ipl_record")


def test_known_full_given_name_blocks_a_wrong_initials_match(ds, register):
    # RG Sharma is "Rohit"; "Rahul Sharma" must go to R Sharma, never to Rohit.
    got = _link(ds, register, ["Rahul Sharma"])
    assert got["Rahul Sharma"] == ("rsh", "initials")


def test_alias_with_inconsistent_initials_is_rejected(ds, register):
    got = _link(ds, register, ["Craig Overton"])
    assert got["Craig Overton"][0] is None


def test_one_id_per_auction_and_ties_stay_unlinked(ds, register):
    # Both claim SA Yadav with the same rule and career distance: neither is guessed.
    got = _link(ds, register, ["Sanjay Yadav", "Sonu Yadav"])
    assert got["Sanjay Yadav"] == (None, "ambiguous")
    assert got["Sonu Yadav"] == (None, "ambiguous")
    # Two Cricsheet candidates for one name, same distance: ambiguous too.
    got = _link(ds, register, ["Kamal Ahmed"], season=2017)
    assert got["Kamal Ahmed"] == (None, "ambiguous")


def test_career_distance_breaks_ties(ds, register):
    # In 2019 only KB Ahmed was still active (K Ahmed's last season was 2018).
    got = _link(ds, register, ["Kamal Ahmed"], season=2020)
    assert got["Kamal Ahmed"] == ("kb", "initials")


def test_overrides_win_and_can_target_one_entry(ds, register):
    overrides = pd.DataFrame({
        "player_name": ["Sanjay Yadav", "Deepak Chahar", "Sonu Yadav"],
        "auction_season": ["", "", "2024"],
        "source_player_id": ["", "", ""],
        "cricsheet_id": ["sy", "", "sy"],
    })
    overrides["key"] = overrides["player_name"].map(lambda s: " ".join(linking.normalise(s)))
    got = _link(ds, register, ["Sanjay Yadav", "Deepak Chahar", "Sonu Yadav"],
                overrides=overrides)
    assert got["Sanjay Yadav"] == ("sy", "override")
    assert got["Deepak Chahar"] == (None, "override_unlinked")
    # The Sonu Yadav override applies to 2024 only, and 'sy' is taken by Sanjay anyway.
    assert got["Sonu Yadav"][0] is None


def test_packaged_overrides_load():
    frame = linking.load_overrides()
    assert {"player_name", "auction_season", "source_player_id", "cricsheet_id", "key"} <= set(
        frame.columns
    )
    assert len(frame) > 0
