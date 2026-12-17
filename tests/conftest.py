from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from auctioniq import config  # noqa: E402
from auctioniq.data import pipeline  # noqa: E402

from synthetic import hand_match, synthetic_auctions, write_random_league  # noqa: E402


@pytest.fixture
def data_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(config, "AUCTION_DIR", tmp_path / "auctions")
    return tmp_path


@pytest.fixture
def hand_ds(data_dirs):
    raw = config.RAW_DIR / "ipl"
    raw.mkdir(parents=True)
    (raw / "900001.json").write_text(json.dumps(hand_match()))
    return pipeline.build("ipl")


@pytest.fixture(scope="session")
def league_ds(tmp_path_factory):
    root = tmp_path_factory.mktemp("league")
    write_random_league(root / "raw" / "ipl")
    return pipeline.build("ipl", raw_root=root / "raw", out_root=root / "processed")


@pytest.fixture(scope="session")
def auction_frame(league_ds):
    from auctioniq.valuation.features import auction_frame as build_frame

    auctions, links = synthetic_auctions()
    return build_frame(league_ds, auctions, links)
