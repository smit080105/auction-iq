"""Download and extract Cricsheet ball-by-ball archives."""

from __future__ import annotations

import io
import logging
import zipfile
from pathlib import Path

import httpx

from .. import config
from ..config import LEAGUES

log = logging.getLogger(__name__)


def download_league(league: str, dest_root: Path | None = None, timeout: float = 120.0) -> Path:
    """Download a league's JSON archive from Cricsheet and extract it to ``dest_root/league``.

    Re-running replaces the folder, so it always mirrors Cricsheet's latest release.
    """
    if league not in LEAGUES:
        raise ValueError(f"Unknown league {league!r}; choose from {sorted(LEAGUES)}")
    url = LEAGUES[league]
    dest = (dest_root or config.RAW_DIR) / league
    log.info("Downloading %s", url)
    with httpx.Client(follow_redirects=True, timeout=timeout) as client:
        resp = client.get(url, headers={"User-Agent": "auction-iq/0.1 (portfolio project)"})
        resp.raise_for_status()

    dest.mkdir(parents=True, exist_ok=True)
    for old in dest.glob("*.json"):
        old.unlink()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        members = [m for m in zf.namelist() if m.endswith(".json")]
        for m in members:
            (dest / Path(m).name).write_bytes(zf.read(m))
    log.info("Extracted %d matches to %s", len(members), dest)
    return dest


def download_register(dest_root: Path | None = None, timeout: float = 120.0) -> Path:
    """Download Cricsheet's people register (``people.csv`` and ``names.csv``).

    ``names.csv`` lists alternative names (often full names, e.g. "Adam Milne" for
    "AF Milne"), which is what lets auction lists be linked to ball-by-ball IDs.
    """
    dest = (dest_root or config.RAW_DIR) / "register"
    dest.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=timeout) as client:
        for name, url in config.REGISTER_FILES.items():
            log.info("Downloading %s", url)
            resp = client.get(url, headers={"User-Agent": "auction-iq/0.1 (portfolio project)"})
            resp.raise_for_status()
            (dest / name).write_bytes(resp.content)
    return dest
