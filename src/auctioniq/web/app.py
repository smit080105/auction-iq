"""FastAPI app: ``auctioniq serve`` runs it at http://localhost:8000.

The API is a thin layer over ``stats.profile`` and ``valuation.report``, the same
functions the CLI uses and the Phase 3 agent will call. Data is loaded once, on first
use, and kept in memory; restart the server after rebuilding data.
"""

from __future__ import annotations

import threading
from functools import lru_cache
from importlib import resources
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse

from .. import __version__
from ..data import pipeline
from ..stats import profile as prof
from ..valuation import report


class _State:
    """Lazily loaded match data and auction frame, shared by all requests."""

    def __init__(self, league: str = "ipl"):
        self.league = league
        self._lock = threading.Lock()
        self._ds = None
        self._frame = None

    @property
    def ds(self):
        with self._lock:
            if self._ds is None:
                self._ds = pipeline.load(self.league)
            return self._ds

    @property
    def frame(self):
        ds = self.ds
        with self._lock:
            if self._frame is None:
                self._frame = report.load_frame(ds)
            return self._frame


def create_app(league: str = "ipl") -> FastAPI:
    state = _State(league)
    app = FastAPI(title="AuctionIQ", version=__version__,
                  description="IPL player ratings, fair value and expected auction price.")

    def guard(fn, *args, **kwargs) -> Any:
        """Turn the library's errors into HTTP errors with a readable message."""
        try:
            return fn(*args, **kwargs)
        except LookupError as e:
            raise HTTPException(404, str(e.args[0]) if e.args else str(e)) from e
        except FileNotFoundError as e:
            raise HTTPException(503, str(e)) from e
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @lru_cache(maxsize=1)
    def cached_backtest() -> dict[str, Any]:
        return report.backtest_report(state.ds, frame=state.frame)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> str:
        return resources.files("auctioniq.web").joinpath("index.html").read_text("utf-8")

    @app.get("/api/meta")
    def meta() -> dict[str, Any]:
        """Seasons available, for the UI's pickers."""
        ds, frame = guard(lambda: state.ds), guard(lambda: state.frame)
        seasons = sorted(int(s) for s in frame["auction_season"].unique())
        return {"version": __version__, "league": league,
                "match_seasons": [int(s) for s in ds.seasons],
                "auction_seasons": seasons, "next_auction": seasons[-1] + 1}

    @app.get("/api/players")
    def players(q: str = Query(..., min_length=2), limit: int = 12) -> list[dict[str, Any]]:
        """Name search over auction lists and the ball-by-ball data, for autocomplete."""
        ql = q.strip().lower()
        frame = guard(lambda: state.frame)
        hits = frame[frame["player_name"].str.lower().str.contains(ql, regex=False)]
        out: dict[str, dict[str, Any]] = {}
        for name, g in hits.groupby("player_name"):
            out[name.lower()] = {"name": name, "source": "auction",
                                 "seasons": sorted(int(s) for s in g["auction_season"])}
        ds = state.ds
        for rec in ds.find_player(q).itertuples(index=False):
            out.setdefault(rec.name.lower(), {"name": rec.name, "source": "matches",
                                              "seasons": []})
        ranked = sorted(out.values(), key=lambda r: (not r["name"].lower().startswith(ql),
                                                     r["source"] != "auction", r["name"]))
        return ranked[:limit]

    @app.get("/api/value")
    def value(
        player: str,
        season: int | None = None,
        base_price: float | None = Query(None, gt=0, le=50),
        overseas: bool | None = None,
        capped: bool | None = None,
        role: str | None = None,
    ) -> dict[str, Any]:
        """Fair value, P(sold) and expected price for one player in one auction."""
        return guard(report.value_player, state.ds, player, season=season, frame=state.frame,
                     base_price=base_price, overseas=overseas, capped=capped, role=role)

    @app.get("/api/auction-board")
    def auction_board(
        season: int,
        sort: str = "expected",
        top: int = Query(50, ge=1, le=1000),
        sold_only: bool = False,
    ) -> dict[str, Any]:
        """Predictions next to outcomes for every player in one auction."""
        return guard(report.auction_board, state.ds, season, frame=state.frame, sort=sort,
                     top=top, sold_only=sold_only)

    @app.get("/api/backtest")
    def backtest() -> dict[str, Any]:
        """Walk-forward accuracy of the model and two baselines (cached)."""
        return guard(cached_backtest)

    @app.get("/api/profile")
    def profile(player: str, as_of: int | None = None) -> dict[str, Any]:
        """Career, phase, season and rating tables for one player (Cricsheet names)."""
        return guard(prof.player_profile, state.ds, player, ref_season=as_of)

    @app.get("/api/leaderboard")
    def leaderboard(
        kind: str = Query("batting", pattern="^(batting|bowling)$"),
        phase: str = Query("all", pattern="^(all|powerplay|middle|death)$"),
        metric: str = "raa_per_100",
        min_balls: int = Query(120, ge=0),
        top: int = Query(20, ge=1, le=200),
        as_of: int | None = None,
    ) -> list[dict[str, Any]]:
        """Players ranked on a recency-weighted, shrunk rating."""
        return guard(prof.leaderboard, state.ds, kind=kind, metric=metric, phase=phase,
                     min_balls=min_balls, top=top, ref_season=as_of)

    return app


def serve(host: str = "127.0.0.1", port: int = 8000, league: str = "ipl") -> None:
    import uvicorn

    uvicorn.run(create_app(league), host=host, port=port)
