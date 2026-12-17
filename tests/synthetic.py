"""Builders for Cricsheet-format match JSON, used by the tests.

``hand_match()`` is a tiny match with hand-computed answers covering the tricky accounting
rules. ``random_season()`` generates many realistic-looking matches for end-to-end tests.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any


def _d(batter, bowler, non_striker, bat=0, extras=None, wicket=None, non_boundary=False):
    extras = extras or {}
    runs = {"batter": bat, "extras": sum(extras.values()), "total": bat + sum(extras.values())}
    if non_boundary:
        runs["non_boundary"] = True
    d: dict[str, Any] = {"batter": batter, "bowler": bowler, "non_striker": non_striker,
                         "runs": runs}
    if extras:
        d["extras"] = extras
    if wicket:
        d["wickets"] = [wicket]
    return d


def hand_match() -> dict[str, Any]:
    a = ["A1", "A2", "A3", "A4", "A5"]
    b = ["B1", "B2", "B3"]
    registry = {n: f"id_{n}" for n in a + b}
    return {
        "meta": {"data_version": "1.1.0"},
        "info": {
            "dates": ["2023-04-01"],
            "season": "2023",
            "match_type": "T20",
            "event": {"name": "Indian Premier League", "match_number": 1},
            "teams": ["Team A", "Team B"],
            "venue": "Test Ground",
            "city": "Testville",
            "toss": {"winner": "Team A", "decision": "bat"},
            "outcome": {"winner": "Team A", "by": {"runs": 10}},
            "player_of_match": ["A1"],
            "players": {"Team A": a, "Team B": b},
            "registry": {"people": registry},
        },
        "innings": [
            {
                "team": "Team A",
                "overs": [
                    {"over": 0, "deliveries": [
                        _d("A1", "B1", "A2", bat=4),
                        _d("A1", "B1", "A2", extras={"wides": 1}),
                        _d("A1", "B1", "A2", bat=6, extras={"noballs": 1}),
                        _d("A1", "B1", "A2", extras={"legbyes": 2}),
                        _d("A1", "B1", "A2", wicket={"player_out": "A1", "kind": "caught",
                                                     "fielders": [{"name": "B2"}]}),
                        _d("A3", "B1", "A2", bat=1),
                        _d("A2", "B1", "A3", wicket={"player_out": "A3", "kind": "run out",
                                                     "fielders": [{"name": "B2"}]}),
                        _d("A2", "B1", "A4"),
                    ]},
                    {"over": 16, "deliveries": [
                        _d("A2", "B3", "A4", bat=6),
                        _d("A2", "B3", "A4", wicket={"player_out": "A2", "kind": "bowled"}),
                        _d("A4", "B3", "A5", bat=1),
                        _d("A4", "B3", "A5"),
                        _d("A4", "B3", "A5"),
                        _d("A4", "B3", "A5", extras={"byes": 4}),
                    ]},
                ],
            },
            {
                "team": "Team B",
                "overs": [
                    {"over": 0, "deliveries": [
                        _d("B1", "A5", "B2"),
                        _d("B1", "A5", "B2"),
                        _d("B1", "A5", "B2", bat=4),
                        _d("B1", "A5", "B2", bat=6),
                        _d("B1", "A5", "B2", bat=1),
                        _d("B1", "A5", "B2",
                           wicket={"player_out": "B1", "kind": "retired hurt"}),
                    ]},
                ],
            },
            {
                "team": "Team A",
                "super_over": True,
                "overs": [{"over": 0, "deliveries": [_d("A1", "B1", "A2", bat=6)]}],
            },
        ],
    }


def random_match(rng: random.Random, season: int, idx: int,
                 squads: dict[str, list[str]]) -> dict[str, Any]:
    t1, t2 = rng.sample(sorted(squads), 2)
    teams = [t1, t2]
    xi = {t: squads[t][:11] for t in teams}
    registry = {n: f"id_{n.replace(' ', '_')}" for t in teams for n in xi[t]}
    innings, totals = [], {}
    for bat_team in teams:
        bowl_team = t2 if bat_team == t1 else t1
        order = list(xi[bat_team])
        bowlers = xi[bowl_team][6:11]
        striker, non_striker, nxt = order[0], order[1], 2
        overs, total, wkts = [], 0, 0
        for ov in range(20):
            bowler = bowlers[ov % 5]
            # Each bowler has a "skill" baked into their name index for signal in tests.
            skill = int(bowler.split("_")[-1]) / 10
            dels, legal = [], 0
            while legal < 6 and wkts < 10:
                r = rng.random()
                death = ov >= 15
                if r < 0.04:
                    dels.append(_d(striker, bowler, non_striker, extras={"wides": 1}))
                    total += 1
                    continue
                legal += 1
                if r < 0.04 + 0.05 * (1 + skill):
                    kind = rng.choice(["caught", "bowled", "lbw", "caught", "run out"])
                    w = {"player_out": striker, "kind": kind}
                    if kind in ("caught", "run out"):
                        w["fielders"] = [{"name": rng.choice(xi[bowl_team])}]
                    dels.append(_d(striker, bowler, non_striker, wicket=w))
                    wkts += 1
                    if wkts < 10:
                        striker, nxt = order[nxt], nxt + 1
                    continue
                weights = [35, 35, 10, 1, 12, 7 + (6 if death else 0)]
                bat = rng.choices([0, 1, 2, 3, 4, 6], weights=weights)[0]
                dels.append(_d(striker, bowler, non_striker, bat=bat))
                total += bat
                if bat % 2 == 1:
                    striker, non_striker = non_striker, striker
            striker, non_striker = non_striker, striker
            overs.append({"over": ov, "deliveries": dels})
            if wkts >= 10:
                break
        totals[bat_team] = total
        innings.append({"team": bat_team, "overs": overs})
    winner = max(totals, key=totals.get) if totals[t1] != totals[t2] else None
    outcome = {"winner": winner, "by": {"runs": 1}} if winner else {"result": "no result"}
    return {
        "meta": {"data_version": "1.1.0"},
        "info": {
            "dates": [f"{season}-04-{(idx % 28) + 1:02d}"],
            "season": str(season), "match_type": "T20",
            "event": {"name": "Synthetic League"}, "teams": teams,
            "venue": rng.choice(["Ground X", "Ground Y"]), "city": "Synth",
            "toss": {"winner": t1, "decision": "bat"}, "outcome": outcome,
            "players": xi, "registry": {"people": registry},
        },
        "innings": innings,
    }


def write_random_league(dest: Path, seasons=range(2019, 2025), per_season=20, seed=7) -> Path:
    rng = random.Random(seed)
    squads = {f"Team {c}": [f"{c} Player_{i}" for i in range(11)] for c in "PQRS"}
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for s in seasons:
        for i in range(per_season):
            n += 1
            (dest / f"{100000 + n}.json").write_text(json.dumps(random_match(rng, s, i, squads)))
    return dest


def synthetic_auctions(seasons=range(2021, 2025), seed=11):
    """Auction outcomes for the random league's players, plus a few newcomers.

    Better bowlers (higher index, see ``random_match``) are likelier to sell and to sell
    above base, so a model using performance has real signal to find. Returns
    ``(auctions, links)`` in the same shape as the official CSV and ``player_links.csv``.
    """
    rng = random.Random(seed)
    rows, links = [], []
    for season in seasons:
        entries = [(f"{c} Player_{i}", f"id_{c}_Player_{i}", i) for c in "PQRS"
                   for i in range(11)]
        entries += [(f"Newcomer {season}{k}", None, 0) for k in range(6)]
        for name, cid, skill in entries:
            base = rng.choice([0.2, 0.2, 0.5, 1.0, 2.0])
            quality = skill / 10 + rng.random() * 0.5
            sold = rng.random() < 0.25 + 0.5 * quality
            price = None
            if sold:
                contested = rng.random() < 0.2 + 0.6 * quality
                price = round(base * (1 + 6 * quality * rng.random()), 2) if contested else base
            sid = f"{name}-src"
            rows.append({
                "auction_season": season, "player_name": name,
                "status": "sold" if sold else "unsold", "base_price_crore": base,
                "sold_price_crore": price, "team": "Team P" if sold else "",
                "role": "Bowler" if skill >= 6 else "Batter", "nationality": "India",
                "is_overseas": skill % 3 == 0, "capped": skill > 4, "rtm_used": False,
                "source_player_id": sid, "source_url": "synthetic",
            })
            links.append({"auction_season": season, "source_player_id": sid,
                          "player_name": name, "cricsheet_id": cid,
                          "cricsheet_name": name if cid else None,
                          "link_method": "alias" if cid else "no_ipl_record"})
    import pandas as pd

    return pd.DataFrame(rows), pd.DataFrame(links)
