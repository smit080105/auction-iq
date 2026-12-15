"""Parse Cricsheet match JSON into flat tables.

Produces four tables:

* ``matches``     – one row per match (teams, venue, toss, result).
* ``deliveries``  – one row per ball, with the accounting already resolved
                    (balls faced, legal balls, runs charged to the bowler, phase).
* ``dismissals``  – one row per wicket (a ball can, rarely, have two).
* ``appearances`` – one row per player per match (the playing squad, incl. impact subs).

Players are keyed by Cricsheet's stable registry ID, never by name, because names collide.
Spec: https://cricsheet.org/format/json/
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import BOWLER_WICKET_KINDS, PHASES

NOT_OUT_KINDS = frozenset({"retired hurt", "retired not out"})


def phase_of(over: int) -> str:
    for name, overs in PHASES.items():
        if over in overs:
            return name
    return "other"  # overs beyond 20 shouldn't exist in T20 but don't crash on bad data


@dataclass
class ParsedMatch:
    match: dict[str, Any]
    deliveries: list[dict[str, Any]] = field(default_factory=list)
    dismissals: list[dict[str, Any]] = field(default_factory=list)
    appearances: list[dict[str, Any]] = field(default_factory=list)


def _season(info: dict[str, Any]) -> int:
    # Cricsheet seasons can be "2007/08" or "2020/21"; the year of the first match date
    # is unambiguous and matches how the IPL names its editions.
    return int(info["dates"][0][:4])


def parse_match(data: dict[str, Any], match_id: str, league: str) -> ParsedMatch:
    info = data["info"]
    registry: dict[str, str] = info.get("registry", {}).get("people", {})

    def pid(name: str | None) -> str | None:
        return registry.get(name, f"name:{name}") if name else None

    outcome = info.get("outcome", {})
    winner = outcome.get("winner") or outcome.get("eliminator")
    teams = info["teams"]
    toss = info.get("toss", {})
    pom = info.get("player_of_match") or [None]
    match_row = {
        "match_id": match_id,
        "league": league,
        "season": _season(info),
        "date": info["dates"][0],
        "event_stage": info.get("event", {}).get("stage"),
        "venue": info.get("venue"),
        "city": info.get("city"),
        "team1": teams[0],
        "team2": teams[1],
        "toss_winner": toss.get("winner"),
        "toss_decision": toss.get("decision"),
        "winner": winner,
        "result": "win" if outcome.get("winner") else outcome.get("result", "unknown"),
        "method": outcome.get("method"),
        "player_of_match_id": pid(pom[0]),
    }
    pm = ParsedMatch(match=match_row)

    for team, names in info.get("players", {}).items():
        for name in names:
            pm.appearances.append(
                {"match_id": match_id, "team": team, "player_id": pid(name), "player": name}
            )

    regular_innings = 0
    for inn in data.get("innings", []):
        super_over = bool(inn.get("super_over", False))
        if not super_over:
            regular_innings += 1
        innings_no = regular_innings if not super_over else 0
        batting_team = inn["team"]
        bowling_team = teams[1] if batting_team == teams[0] else teams[0]

        for over_obj in inn.get("overs", []):
            over = int(over_obj["over"])
            for seq, d in enumerate(over_obj.get("deliveries", []), start=1):
                extras = d.get("extras", {})
                runs = d["runs"]
                wides = int(extras.get("wides", 0))
                noballs = int(extras.get("noballs", 0))
                byes = int(extras.get("byes", 0))
                legbyes = int(extras.get("legbyes", 0))
                penalty = int(extras.get("penalty", 0))
                runs_batter = int(runs.get("batter", runs.get("batsman", 0)))
                wickets = d.get("wickets", [])
                row = {
                    "match_id": match_id,
                    "league": league,
                    "season": match_row["season"],
                    "venue": match_row["venue"],
                    "innings": innings_no,
                    "super_over": super_over,
                    "batting_team": batting_team,
                    "bowling_team": bowling_team,
                    "over": over,
                    "ball_seq": seq,
                    "phase": phase_of(over),
                    "batter": d["batter"],
                    "batter_id": pid(d["batter"]),
                    "non_striker_id": pid(d.get("non_striker")),
                    "bowler": d["bowler"],
                    "bowler_id": pid(d["bowler"]),
                    "runs_batter": runs_batter,
                    "runs_extras": int(runs.get("extras", 0)),
                    "runs_total": int(runs.get("total", 0)),
                    "wides": wides,
                    "noballs": noballs,
                    "byes": byes,
                    "legbyes": legbyes,
                    "penalty": penalty,
                    # A wide is not a ball faced; a no-ball is.
                    "ball_faced": wides == 0,
                    # Only legal deliveries count toward the bowler's overs.
                    "legal_ball": wides == 0 and noballs == 0,
                    # Byes, leg-byes and penalties are not charged to the bowler.
                    "bowler_runs": runs_batter + wides + noballs,
                    "is_four": runs_batter == 4 and not d.get("runs", {}).get("non_boundary"),
                    "is_six": runs_batter == 6,
                    "is_wicket": bool(wickets),
                    "bowler_wicket": any(w.get("kind") in BOWLER_WICKET_KINDS for w in wickets),
                }
                pm.deliveries.append(row)

                for w in wickets:
                    kind = w.get("kind")
                    pm.dismissals.append(
                        {
                            "match_id": match_id,
                            "season": match_row["season"],
                            "innings": innings_no,
                            "super_over": super_over,
                            "over": over,
                            "ball_seq": seq,
                            "phase": phase_of(over),
                            "player_out_id": pid(w.get("player_out")),
                            "player_out": w.get("player_out"),
                            "kind": kind,
                            "counts_as_out": kind not in NOT_OUT_KINDS,
                            "bowler_id": pid(d["bowler"]),
                            "credited_to_bowler": kind in BOWLER_WICKET_KINDS,
                            "fielder_ids": [pid(f.get("name")) for f in w.get("fielders", [])
                                            if f.get("name")],
                        }
                    )
    return pm


def parse_files(paths: Iterable[Path], league: str) -> list[ParsedMatch]:
    out = []
    for p in sorted(paths):
        with open(p, encoding="utf-8") as fh:
            data = json.load(fh)
        info = data.get("info", {})
        # Skip anything that isn't a completed-format T20 (Cricsheet is consistent, but be safe).
        if info.get("match_type") not in (None, "T20"):
            continue
        out.append(parse_match(data, match_id=p.stem, league=league))
    return out
