"""Command-line interface.

    auctioniq download ipl          # fetch Cricsheet data
    auctioniq build ipl             # parse JSON -> Parquet
    auctioniq profile "JJ Bumrah"   # full player profile
    auctioniq top --kind bowling --phase death --min-balls 200

    auctioniq download register     # Cricsheet people register (for name linking)
    auctioniq auction-data          # official IPL auction outcomes
    auctioniq link                  # link auction names to Cricsheet IDs
    auctioniq value "Rishabh Pant"  # fair value and expected price
    auctioniq auction-board --season 2025
    auctioniq backtest              # walk-forward accuracy vs baselines
    auctioniq calibrate             # re-derive the rating constants from data
    auctioniq serve                 # web app at http://localhost:8000
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from .config import LEAGUES

DOWNLOADS = sorted([*LEAGUES, "register"])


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


def _print_valuation(v: dict) -> None:
    perf, val = v["performance"], v["valuation"]
    flags = ", ".join(f for f, on in (("overseas", v["is_overseas"]), ("capped", v["capped"]))
                      if on) or "Indian, uncapped"
    print(f"\n{v['player']} - {v['auction_season']} auction  ({v['role']}, {flags}, "
          f"base {v['base_price_crore']} cr)")
    if perf["has_ipl_record"]:
        print(f"IPL record before the auction: {perf['ipl_matches_before']} matches; "
              f"batting {perf['batting_raa_per_100']:+} and bowling "
              f"{perf['bowling_raa_per_100']:+} runs above average per 100 balls")
        print(f"Projected {perf['expected_balls_faced']} balls faced and "
              f"{perf['expected_balls_bowled']} bowled a season -> "
              f"{perf['runs_above_replacement']} runs above replacement")
    else:
        print("No IPL record: valued on base price and attributes only.")
    fair = "n/a" if val["fair_value_crore"] is None else f"{val['fair_value_crore']} cr"
    lo, hi = val["price_range_80pct_crore"]
    print(f"\n  Fair value (performance only)  {fair}")
    print(f"  Chance of being sold           {val['p_sold']:.0%}")
    print(f"  Chance of a bidding war        {val['p_bidding_war_if_sold']:.0%} "
          "(price above base, if sold)")
    print(f"  Expected price if sold         {val['expected_price_if_sold_crore']} cr "
          f"(80% range {lo}-{hi} cr)")
    if "actual" in v and v["actual"]["status"]:
        a = v["actual"]
        what = (f"sold to {a['team']} for {a['price_crore']} cr" if a["status"] == "sold"
                else "went unsold")
        print(f"  Actual                         {what}")
    avg = v["average_entry"]
    print(f"\nWhat moved the price, vs an average entry ({avg['p_bidding_war']:.0%} chance of a "
          f"bidding war, x{avg['premium_if_contested']} base if contested):")
    print(_table([{"feature": f["feature"], "bidding-war odds": f"x{f['bidding_war_odds']}",
                   "premium if contested": f"x{f['premium_factor']}"}
                  for f in v["price_drivers"]]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="auctioniq", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_dl = sub.add_parser("download", help="Download Cricsheet data (a league or the register)")
    p_dl.add_argument("league", choices=DOWNLOADS)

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

    sub.add_parser("link", help="Link auction-list names to Cricsheet player IDs")

    sub.add_parser("calibrate", help="Derive wicket value, half-life and shrinkage from data")

    p_v = sub.add_parser("value", help="Fair value and expected auction price for a player")
    p_v.add_argument("player")
    p_v.add_argument("--season", type=int, default=None,
                     help="Auction season (default: the player's latest auction)")
    p_v.add_argument("--base-price", type=float, default=None,
                     help="Base price in crore, for a what-if or a future auction")
    p_v.add_argument("--overseas", action=argparse.BooleanOptionalAction, default=None)
    p_v.add_argument("--capped", action=argparse.BooleanOptionalAction, default=None)
    p_v.add_argument("--role", choices=["batter", "bowler", "all-rounder", "wicketkeeper"])
    p_v.add_argument("--json", action="store_true")

    p_ab = sub.add_parser("auction-board", help="Predictions vs outcomes for one auction")
    p_ab.add_argument("--season", type=int, required=True)
    p_ab.add_argument("--sort", default="expected",
                      choices=["expected", "fair", "gap", "actual", "p_sold"])
    p_ab.add_argument("--top", type=int, default=25)
    p_ab.add_argument("--sold-only", action="store_true")
    p_ab.add_argument("--json", action="store_true")

    p_bt = sub.add_parser("backtest", help="Walk-forward backtest of the valuation model")
    p_bt.add_argument("--out", default=None,
                      help="CSV for every prediction (default: data/auctions/backtest.csv)")
    p_bt.add_argument("--json", action="store_true")

    p_s = sub.add_parser("serve", help="Run the web app (http://localhost:8000)")
    p_s.add_argument("--host", default="127.0.0.1")
    p_s.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    # Windows consoles may not encode every character in player names or output.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(message)s")

    # Imported lazily so `--help` is fast.
    from . import config
    from .data import auctions, download, linking, pipeline
    from .stats import profile as prof

    try:
        if args.cmd == "download" and args.league == "register":
            dest = download.download_register()
            print(f"Downloaded the Cricsheet register to {dest}")
        elif args.cmd == "download":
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
        elif args.cmd == "link":
            links = linking.build_links(pipeline.load("ipl"))
            counts = links["link_method"].value_counts()
            print(f"Linked {links['cricsheet_id'].notna().sum():,} of {len(links):,} auction "
                  f"entries to Cricsheet IDs -> {config.AUCTION_DIR / 'player_links.csv'}")
            print(_table([{"method": k, "entries": int(v)} for k, v in counts.items()]))
        elif args.cmd == "serve":
            try:
                from .web.app import serve
            except ImportError:
                print('error: the web app needs extra packages: pip install -e ".[web]"',
                      file=sys.stderr)
                return 1
            print(f"AuctionIQ running at http://{args.host}:{args.port}  (Ctrl+C to stop)")
            serve(host=args.host, port=args.port)
        elif args.cmd == "calibrate":
            from .stats import calibrate

            ds = pipeline.load("ipl")
            wv = calibrate.wicket_run_value(ds)
            print("Run value of a wicket (first-innings run expectancy):")
            print(_table([wv]))
            tuned = calibrate.tune_rating_params(ds)
            tuned.pop("grid")
            print("\nRecency half-life and shrinkage (next-season prediction error):")
            print(json.dumps(tuned, indent=2))
            print("\nCopy any values you accept into src/auctioniq/config.py.")
        elif args.cmd in ("value", "auction-board", "backtest"):
            from .valuation import report

            ds = pipeline.load("ipl")
            frame = report.load_frame(ds)
            if args.cmd == "value":
                v = report.value_player(ds, args.player, season=args.season, frame=frame,
                                        base_price=args.base_price, overseas=args.overseas,
                                        capped=args.capped, role=args.role)
                print(json.dumps(v, indent=2)) if args.json else _print_valuation(v)
            elif args.cmd == "auction-board":
                b = report.auction_board(ds, args.season, frame=frame, sort=args.sort,
                                         top=args.top, sold_only=args.sold_only)
                if args.json:
                    print(json.dumps(b, indent=2))
                else:
                    trained = b["model"]["train_seasons"]
                    print(f"{args.season} auction: model trained on {trained[0]}-{trained[-1]}")
                    print(_table(b["players"]))
            else:
                from pathlib import Path

                out = Path(args.out) if args.out else config.AUCTION_DIR / "backtest.csv"
                r = report.backtest_report(ds, frame=frame, out=out)
                if args.json:
                    print(json.dumps(r, indent=2))
                else:
                    print(_table(r["metrics"]))
                    print(f"\nEvery prediction saved to {out}")
    except (auctions.AuctionDataError, FileNotFoundError, LookupError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
