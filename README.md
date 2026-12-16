# AuctionIQ

**An agentic auction analyst for the IPL and WPL.** AuctionIQ turns ball-by-ball data into
context-adjusted player ratings, then (in later phases) estimates each player's *fair value*,
*expected auction price* and *team-specific max bid*, with a Claude agent that explains its
reasoning.

> Status: **Phase 1 of 4 complete** — data pipeline and stats engine.

## Why not just averages?

Raw averages and strike rates mislead in T20:

| Problem | How AuctionIQ handles it |
|---|---|
| A death-overs finisher and a powerplay opener face very different conditions | Every ball is compared with the league average **for the same season and phase** (runs above average, RAA) |
| League scoring rates drift year to year | Baselines are recomputed per season |
| Last season matters more than five seasons ago | Recency weighting (weight halves every 2 seasons) |
| A player with 40 balls can post any number | Empirical-Bayes shrinkage toward the league rate, plus a `confidence` label |
| A team's win % mostly reflects the team | Reported for context only, never used as a rating |

## Roadmap

- [x] **Phase 1** — Cricsheet pipeline → Parquet; batting/bowling by phase and season; RAA,
      recency-weighted shrunk ratings; CLI; tests and CI
- [ ] **Phase 2** — Valuation: fair value, expected price from past auctions, backtest
- [ ] **Phase 3** — Claude Agent SDK agent with tools, FastAPI backend, dashboard
- [ ] **Phase 4** — WPL and uncapped players (Syed Mushtaq Ali Trophy), Docker, live demo

### Phase 2 auction data

Auction results are separate from Cricsheet match data. Download the official IPL sold and
unsold lists for the seasons currently available in the IPL archive (2021–2027):

```bash
auctioniq auction-data
```

The CSV is written to `data/auctions/ipl_auction_outcomes.csv`; it contains auction season,
player, sold status, base and winning price in crore INR, team, player attributes, source player
ID, and the source URL for each row. Retained players are not auction results and are excluded.
Use `--from-season` and `--through-season` to fetch a smaller range.

The official IPL archive used by this command does not provide complete auction lists before
2021. Older seasons are intentionally not inferred from retained-player salaries or mixed into
this file from unverified sources. The downloaded data stays local and is ignored by Git because
the [IPL website terms](https://www.iplt20.com/terms-and-conditions) restrict redistribution
without written permission. Verify those terms and obtain permission before sharing the CSV.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

auctioniq download ipl        # ~1,100 matches from cricsheet.org
auctioniq build ipl           # parse JSON -> data/processed/ipl/*.parquet

auctioniq profile "JJ Bumrah"
auctioniq profile "V Kohli" --as-of 2023          # only seasons up to 2023
auctioniq top --kind bowling --phase death --min-balls 300
auctioniq top --kind batting --phase powerplay --metric strike_rate
```

Player names follow Cricsheet's convention (initials + surname, for example `RG Sharma`).
Partial names work if they're unambiguous; otherwise the CLI lists the candidates.

## Project layout

```
src/auctioniq/
  config.py          # paths, phase definitions, modelling assumptions (one place)
  cli.py             # `auctioniq` command
  data/
    download.py      # fetch + extract Cricsheet archives
    parse.py         # match JSON -> matches / deliveries / dismissals / appearances
    pipeline.py      # build + load Parquet tables (Dataset)
  stats/
    core.py          # batting & bowling aggregates, league baselines, team record
    ratings.py       # runs above average, recency weighting, shrinkage
    profile.py       # JSON-ready player profile & leaderboards (future agent tools)
tests/
  synthetic.py       # hand-built match with known answers + random league generator
```

## Methodology

**Accounting** follows standard scoring rules: wides aren't balls faced; no-balls are faced
but aren't legal deliveries; byes, leg-byes and penalties aren't charged to the bowler; run
outs aren't bowler wickets; *retired hurt* isn't a dismissal; super overs are excluded.

**Phases**: powerplay = overs 1–6, middle = 7–15, death = 16–20.

**Runs above average** (per season × phase):

- Batting: `(runs − balls × league runs/ball) − (outs − balls × league outs/ball) × W`
- Bowling: `(balls × league runs/ball − runs conceded) + (wickets − balls × league wkts/ball) × W`

where `W` is the run value of a wicket (`WICKET_RUN_VALUE = 6`, to be calibrated in
Phase 2). Positive is better than average for both. The league sums to exactly zero by
construction, which is checked by a test.

**Ratings** weight each season by `0.5 ** (age / 2)` and shrink toward the league rate as
if the player had 120 extra balls at league average. All constants are in `config.py`.

**Known limitations** (planned work): no pace/spin split yet, since Cricsheet doesn't record
bowling style; no venue adjustment; fielding isn't rated.

## Development

```bash
pytest            # unit + end-to-end tests on synthetic Cricsheet-format data
ruff check .
```

CI runs both on Python 3.10–3.12 for every push and pull request.

## Data and licence

Match data comes from [Cricsheet](https://cricsheet.org) (ODC-By licence); please credit
Cricsheet if you publish results. This is an independent portfolio project, not affiliated
with the BCCI, the IPL, the WPL or any franchise. Code is MIT-licensed.
