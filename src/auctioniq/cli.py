"""Command-line interface.

    auctioniq download ipl          # fetch Cricsheet data
    auctioniq build ipl             # parse JSON -> Parquet
    auctioniq profile "JJ Bumrah"   # full player profile
    auctioniq top --kind bowling --phase death --min-balls 200
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from .config import LEAGUES


def _table(rows: list[dict]) -> str:
    if not rows:
        return "(no rows)"
    cols = list(rows[0])
    widths = {c: max(len(str(c)), *(len(str(r.get(c, ""))) for r in rows)) for c in cols}
    line = "  ".join(str(c).ljust(widths[c]) for c in cols)
    sep = "  ".join("-" * widths[c] for c in cols)
    body = ["  ".join(str(r.get(c, "")).ljust(widths[c]) for c in cols) for r in rows]
    return "\n".join([line, sep, *body])


def _print_profile(p: dict) -> None:
    print(f"\n{p['name']}  ({p['role']}, {p['league'].upper()}, last team: {p['last_team']})")
    print(f"Seasons {p['seasons_played']}  ·  {p['matches']} matches")
    tr = p["team_record_when_in_squad"]
    if tr["win_pct"] is not None:
        print(f"Team won {tr['wins']}/{tr['decided']} decided matches with them in the squad "
              f"({tr['win_pct']}%) — context only, mostly reflects the team.")
    for kind in ("batting", "bowling"):
        sec = p[kind]
        if not sec["career"]:
            continue
        print(f"\n== {kind.upper()} — career ==")
        print(_table([sec["career"]]))
        print(f"\n-- {kind} by phase --")
        print(_table(sec["by_phase"]))
        print(f"\n-- {kind} rating (recency-weighted, shrunk) --")
        print(_table(sec["rating"]))
        print(f"\n-- {kind} by season --")
        print(_table(sec["by_season"]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="auctioniq", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_dl = sub.add_parser("download", help="Download Cricsheet data")
    p_dl.add_argument("league", choices=sorted(LEAGUES))

    p_b = sub.add_parser("build", help="Parse raw JSON into Parquet tables")
    p_b.add_argument("league", choices=sorted(LEAGUES))

    p_a = sub.add_parser("auction-data", help="Download official IPL auction outcomes")
    p_a.add_argument("--from-season", type=int, default=2021)
    p_a.add_argument("--through-season", type=int, default=2027)

    p_p = sub.add_parser("profile", help="Show a player profile")
    p_p.add_argument("player")
    p_p.add_argument("--league", default="ipl", choices=sorted(LEAGUES))
    p_p.add_argument("--as-of", type=int, default=None, help="Only use seasons up to this one")
    p_p.add_argument("--json", action="store_true")

    p_t = sub.add_parser("top", help="Leaderboard")
    p_t.add_argument("--league", default="ipl", choices=sorted(LEAGUES))
    p_t.add_argument("--kind", default="batting", choices=["batting", "bowling"])
    p_t.add_argument("--phase", default="all", choices=["all", "powerplay", "middle", "death"])
    p_t.add_argument("--metric", default="raa_per_100")
    p_t.add_argument("--min-balls", type=int, default=120)
    p_t.add_argument("--top", type=int, default=15)
    p_t.add_argument("--as-of", type=int, default=None)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(message)s")

    # Imported lazily so `--help` is fast.
    from .data import auctions, download, pipeline
    from .stats import profile as prof

    try:
        if args.cmd == "download":
            dest = download.download_league(args.league)
            print(f"Downloaded {args.league} to {dest}")
        elif args.cmd == "build":
            ds = pipeline.build(args.league)
            print(f"Built {args.league}: {len(ds.matches)} matches, {len(ds.deliveries):,} balls, "
                  f"{len(ds.players)} players, seasons {ds.seasons[0]}–{ds.seasons[-1]}")
        elif args.cmd == "auction-data":
            path, count = auctions.download_auction_history(
                start_season=args.from_season, end_season=args.through_season
            )
            print(f"Saved {count:,} auction outcomes to {path}")
        elif args.cmd == "profile":
            ds = pipeline.load(args.league)
            p = prof.player_profile(ds, args.player, ref_season=args.as_of)
            print(json.dumps(p, indent=2)) if args.json else _print_profile(p)
        elif args.cmd == "top":
            ds = pipeline.load(args.league)
            rows = prof.leaderboard(ds, kind=args.kind, metric=args.metric, phase=args.phase,
                                    min_balls=args.min_balls, top=args.top,
                                    ref_season=args.as_of)
            print(_table(rows))
    except (auctions.AuctionDataError, FileNotFoundError, LookupError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
