# AuctionIQ

**An agentic auction analyst for the IPL and WPL.** AuctionIQ turns ball-by-ball data into
context-adjusted player ratings, then estimates each player's *fair value*, *chance of being
sold* and *expected auction price*, backtested on every IPL auction since 2021. Later phases
add a *team-specific max bid* and a Claude agent that explains its reasoning.

> Status: **Phase 2 of 4 complete** — data pipeline, stats engine and valuation model.

## Why not just averages?

Raw averages and strike rates mislead in T20:

| Problem | How AuctionIQ handles it |
|---|---|
| A death-overs finisher and a powerplay opener face very different conditions | Every ball is compared with the league average **for the same season and phase** (runs above average, RAA) |
| League scoring rates drift year to year | Baselines are recomputed per season |
| Last season matters more than five seasons ago | Recency weighting (weight halves every 3 seasons) |
| A player with 40 balls can post any number | Empirical-Bayes shrinkage toward the league rate, plus a `confidence` label |
| A team's win % mostly reflects the team | Reported for context only, never used as a rating |

## Roadmap

- [x] **Phase 1** — Cricsheet pipeline → Parquet; batting/bowling by phase and season; RAA,
      recency-weighted shrunk ratings; CLI; tests and CI
- [x] **Phase 2** — Valuation: auction data, name linking, calibrated ratings, fair value,
      sale probability and expected price, walk-forward backtest
- [ ] **Phase 3** — Claude Agent SDK agent with tools, FastAPI backend, dashboard
- [ ] **Phase 4** — WPL and uncapped players (Syed Mushtaq Ali Trophy), Docker, live demo

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

auctioniq download ipl        # ~1,200 matches from cricsheet.org
auctioniq build ipl           # parse JSON -> data/processed/ipl/*.parquet

auctioniq profile "JJ Bumrah"
auctioniq profile "V Kohli" --as-of 2023          # only seasons up to 2023
auctioniq top --kind bowling --phase death --min-balls 300
auctioniq top --kind batting --phase powerplay --metric strike_rate
```

Player names follow Cricsheet's convention (initials + surname, for example `RG Sharma`).
Partial names work if they're unambiguous; otherwise the CLI lists the candidates.

### Valuation (Phase 2)

```bash
auctioniq download register   # Cricsheet people register, for linking names
auctioniq auction-data        # official IPL sold/unsold lists, 2021-2027
auctioniq link                # auction names -> Cricsheet IDs

auctioniq value "Rishabh Pant"                       # latest auction, with the outcome
auctioniq value "Mitchell Starc" --season 2024
auctioniq value "JJ Bumrah" --season 2028 --base-price 2 --capped   # a what-if
auctioniq auction-board --season 2025 --sort gap     # fair value vs expected price
auctioniq backtest                                   # accuracy vs baselines, every prediction to CSV
auctioniq calibrate                                  # re-derive the rating constants
```

Every command takes `--json` where it makes sense; the same functions
(`valuation/report.py`) will be the Phase 3 agent's tools.

### Web app

```bash
pip install -e ".[web]"       # FastAPI + uvicorn (already included in .[dev])
auctioniq serve               # open http://localhost:8000
```

Tabs for valuing a player (including what-ifs for a future auction), each auction's board of
predictions vs outcomes, leaderboards, full player stats and the backtest. The JSON API it
uses is documented at http://localhost:8000/docs.

### Auction data

The CSV is written to `data/auctions/ipl_auction_outcomes.csv`; it contains auction season,
player, sold status, base and winning price in crore INR, team, player attributes, source player
ID, and the source URL for each row. Retained players are not auction results and are excluded.
Use `--from-season` and `--through-season` to fetch a smaller range.

The official IPL archive used by this command does not provide complete auction lists before
2021. Older seasons are intentionally not inferred from retained-player salaries or mixed into
this file from unverified sources. The downloaded data stays local and is ignored by Git because
the [IPL website terms](https://www.iplt20.com/terms-and-conditions) restrict redistribution
without written permission. Verify those terms and obtain permission before sharing the CSV.

## Project layout

```
src/auctioniq/
  config.py          # paths, phase definitions, modelling assumptions (one place)
  cli.py             # `auctioniq` command
  data/
    download.py      # fetch + extract Cricsheet archives and the people register
    parse.py         # match JSON -> matches / deliveries / dismissals / appearances
    pipeline.py      # build + load Parquet tables (Dataset)
    auctions.py      # official IPL auction outcomes -> CSV
    linking.py       # auction-list names -> Cricsheet player IDs
    name_overrides.csv  # hand-checked links the rules get wrong
  stats/
    core.py          # batting & bowling aggregates, league baselines, team record
    ratings.py       # runs above average, recency weighting, shrinkage
    calibrate.py     # wicket value, half-life and shrinkage from data
    profile.py       # JSON-ready player profile & leaderboards (future agent tools)
  valuation/
    features.py      # pre-auction features, replacement level, runs above replacement
    model.py         # fair value, P(sold), two-part price model (NumPy)
    backtest.py      # walk-forward backtest with baselines
    report.py        # JSON-ready valuation views (future agent tools)
  web/
    app.py           # FastAPI app: JSON API + `auctioniq serve`
    index.html       # browser UI (no build step)
tests/
  synthetic.py       # hand-built match, random league and synthetic auctions
```

## Methodology

**Accounting** follows standard scoring rules: wides aren't balls faced; no-balls are faced
but aren't legal deliveries; byes, leg-byes and penalties aren't charged to the bowler; run
outs aren't bowler wickets; *retired hurt* isn't a dismissal; super overs are excluded.

**Phases**: powerplay = overs 1–6, middle = 7–15, death = 16–20.

**Runs above average** (per season × phase):

- Batting: `(runs − balls × league runs/ball) − (outs − balls × league outs/ball) × W`
- Bowling: `(balls × league runs/ball − runs conceded) + (wickets − balls × league wkts/ball) × W`

where `W` is the run value of a wicket in that phase. Positive is better than average for
both. The league sums to exactly zero by construction, which is checked by a test.

**Ratings** weight each season by `0.5 ** (age / 3)` and shrink toward the league rate as
if the player had 600 (batting) or 800 (bowling) extra balls at league average. All
constants are in `config.py`.

### Calibration

The rating constants are derived from IPL 2008–2026 by `auctioniq calibrate`, not guessed:

- **Wicket value** comes from a first-innings run-expectancy table (mean runs still to come
  by over and wickets down). A wicket's cost is the drop in expected runs from losing one
  more wicket at that point: **9 runs in the powerplay, 6.5 in the middle overs, 2 at the
  death** (5.1 averaged over all wickets). One flat value overcharged death-over dismissals.
- **Half-life and shrinkage** are chosen by grid search on how well ratings built from
  seasons before *T* predict each player's runs above average in season *T*. The optimum is
  heavy shrinkage (one T20 season is mostly noise) and a 3-season half-life. Even so, the
  ratings cut next-season error by only 7–10% compared with predicting average for
  everyone, so read single-season swings with care.

### Linking auction names to players

The official auction lists and Cricsheet share no ID ("Deepak Chahar" vs "DL Chahar"), so
`auctioniq link` matches names using Cricsheet's register of alternative names. It tries
these rules in order: an exact alias, a looser variant (order, a leading initial, middle
names, particles like "ur"), initials plus surname, and the given name used as the surname
("Varun Chakaravarthy" ~ "CV Varun"). Two safeguards stop the rules over-matching:

- If Cricsheet knows a player's full given name, it must agree ("Rahul Sharma" is never
  linked to RG Sharma, who is Rohit). Aliases whose initials disagree are rejected too;
  the register itself lists "Craig Overton" under his twin Jamie.
- Within one auction each Cricsheet ID goes to at most one entry. Ties are left
  unlinked rather than guessed.

Common surnames still trip the rules, so `src/auctioniq/data/name_overrides.csv` holds
hand-checked fixes; an entry can be limited to one season or source ID (2024 had two
different Shashank Singhs). About 82% of sold entries link to an IPL record; most of the
rest are genuine debutants.

### Valuation

For the auction before season *S*, features use seasons up to *S − 1* only, and the model
is fitted on auctions before *S* only.

- **Runs above replacement (RAR)**: `(rating − replacement) × projected balls / 100` per
  discipline, floored at zero, summed. *Replacement level* is the median rating of players
  with IPL history who went unsold, which is about −1.5 runs per 100 balls: the level a team
  can sign at the base price. *Projected balls* is the player's recency-weighted balls faced
  and bowled per season played.
- **Fair value** is what the market typically pays for that output and nothing else:
  `scale × (1 + RAR) ** elasticity`, fitted on earlier sold players with an IPL record
  (elasticity ≈ 0.67, so the curve is concave like a capped market). It deliberately ignores
  hype, nationality, age and scarcity, so the gap to the expected price shows how much those
  matter. Players with no IPL record have no fair value.
- **P(sold)**: L2-penalised logistic regression on base price, RAR, projected volume, IPL
  matches, whether they played last season, overseas, capped, role and mega-auction flags.
- **Expected price**: a two-part model, because **52% of sold players go for exactly their
  base price**. A logistic regression gives P(bidding war), and a ridge regression gives
  log(price / base) when there is one. The point estimate is the median of that mixture,
  which is the base price itself when a contest is less likely than not. An 80% range comes
  with it, and `value` shows which features moved each part.

### Backtest

Walk-forward: each auction 2022–2027 is predicted by a model fitted on the auctions before
it. Pooled over 2,569 entries (683 sold):

| Method | Mean abs. error (cr) | Median abs. % error | Within 2× | Rank corr. | AUC (sold) | Brier |
|---|---|---|---|---|---|---|
| **AuctionIQ model** | **1.90** | 31% | **62%** | 0.73 | **0.72** | **0.162** |
| Tier baseline¹ | 2.05 | 55% | 56% | 0.70 | 0.65 | 0.186 |
| Base-price baseline² | 2.15 | 0% | 60% | 0.73 | 0.61 | 0.186 |

¹ Median price/base ratio and sale rate of earlier players in the same base-price tier and
overseas group. ² Price = base price; P(sold) = earlier sale rate at that base price.

How to read it: the model clearly improves on **who gets sold** (AUC 0.72 vs 0.61) and
reduces large errors. Ranking the sold players by price is no better than ranking by base
price (0.73), because franchises already price in reputation through the base price. Because
half of all sales are at base, "price = base" has a 0% median error, while still missing the
bidding wars that matter most. Bidding wars remain hard to call: Mitchell Starc's 24.75 crore
in 2024 was predicted at 4.6 crore, with an 80% range up to 15.3. The performance-only fair
value ranks sold players' prices with a Spearman correlation of 0.45, so most of the market is
not explained by on-field output.

**Known limitations** (planned work): no player ages (veterans' projections are too kind;
IPL matches played partly stands in for age), no team purse or squad needs (Phase 3's
team-specific max bid), no pace/spin split since Cricsheet doesn't record bowling style, no
venue adjustment, fielding isn't rated, and only 2021+ auctions are available.

## Development

```bash
pytest            # unit + end-to-end tests on synthetic Cricsheet-format data
ruff check .
```

CI runs both on Python 3.10–3.12 for every push and pull request.

## Data and licence

Match data and the people register come from [Cricsheet](https://cricsheet.org) (ODC-By
licence); please credit Cricsheet if you publish results. This is an independent portfolio project, not affiliated
with the BCCI, the IPL, the WPL or any franchise. Code is MIT-licensed.
