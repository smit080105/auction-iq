"""Link auction-list names (e.g. "Deepak Chahar") to Cricsheet player IDs (e.g. "DL Chahar").

The official auction lists and Cricsheet share no ID, so the link is made by name, in
order of decreasing confidence:

1. ``override`` â€“ a hand-checked entry in ``name_overrides.csv`` (wins over everything).
2. ``alias``    â€“ the normalised full name equals one of Cricsheet's recorded names for
   the player (``names.csv`` / ``people.csv``).
3. ``initials`` â€“ same surname, and the first initial of the auction name equals the first
   Cricsheet initial ("Deepak Chahar" ~ "DL Chahar").
4. ``reversed`` â€“ Cricsheet uses the given name as the surname, as is common for South
   Indian names ("Varun Chakaravarthy" ~ "CV Varun").

Only players who appear in the league's ball-by-ball data are candidates. When several
candidates fit, the one whose IPL career is closest in time to the auction is chosen; if
that is still a tie the row is left unlinked (``ambiguous``) rather than guessed. Players
with no IPL matches stay unlinked (``no_ipl_record``) â€“ they are valued without IPL stats.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from importlib import resources
from io import StringIO
from pathlib import Path

import pandas as pd

from .. import config
from .pipeline import Dataset

log = logging.getLogger(__name__)

LINK_COLUMNS = ("auction_season", "source_player_id", "player_name", "cricsheet_id",
                "cricsheet_name", "link_method")


# Spellings that vary between sources for the same name.
SPELLING_VARIANTS = {
    "mohammed": "mohammad", "muhammad": "mohammad", "mohamed": "mohammad", "mohd": "mohammad",
    "ahmad": "ahmed", "ahamad": "ahmed",
}


def normalise(name: str) -> list[str]:
    """Lower-case ASCII tokens without punctuation: "Mohammed Shami" -> ["mohammad", "shami"]."""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    s = re.sub(r"[-_.]", " ", s.lower())
    tokens = re.sub(r"[^a-z ]", "", s).split()
    return [SPELLING_VARIANTS.get(t, t) for t in tokens]


def _split_cricsheet(name: str) -> tuple[str, str] | None:
    """'DL Chahar' -> ('dl', 'chahar'); returns None if the name isn't initials + surname."""
    parts = str(name).replace(".", " ").split()
    if len(parts) < 2:
        return None
    first = parts[0]
    if not (first.isupper() and first.isalpha() and len(first) <= 4):
        return None
    return first.lower(), " ".join(normalise(" ".join(parts[1:])))


def load_register(root: Path | None = None) -> pd.DataFrame:
    """All known names per Cricsheet identifier, as ``identifier, name``."""
    base = (root or config.RAW_DIR) / "register"
    people_path, names_path = base / "people.csv", base / "names.csv"
    if not people_path.exists() or not names_path.exists():
        raise FileNotFoundError(
            f"No Cricsheet register in {base}. Run `auctioniq download register` first."
        )
    people = pd.read_csv(people_path, dtype=str, usecols=["identifier", "name", "unique_name"])
    names = pd.read_csv(names_path, dtype=str)
    return pd.concat(
        [names[["identifier", "name"]], people[["identifier", "name"]],
         people[["identifier", "unique_name"]].rename(columns={"unique_name": "name"})],
        ignore_index=True,
    ).dropna().drop_duplicates()


def load_overrides(path: Path | None = None) -> pd.DataFrame:
    """Hand-checked links (an empty ``cricsheet_id`` means known to be unlinked).

    Columns: ``player_name, auction_season, source_player_id, cricsheet_id`` – the season
    and source ID are optional and narrow the override to one auction entry.
    """
    if path is None:
        source = resources.files("auctioniq.data").joinpath("name_overrides.csv")
        frame = pd.read_csv(StringIO(source.read_text("utf-8")), dtype=str, comment="#")
    else:
        frame = pd.read_csv(path, dtype=str, comment="#")
    for col in ("auction_season", "source_player_id", "cricsheet_id"):
        if col not in frame.columns:
            frame[col] = ""
    frame = frame.fillna("")
    frame["key"] = frame["player_name"].map(lambda s: " ".join(normalise(s)))
    return frame


METHOD_RANK = {"override": 0, "alias": 1, "alias_variant": 2, "initials": 3, "reversed": 4}


def _prefix_match(a: str, b: str, n: int = 4) -> bool:
    """Same name up to small spelling differences: "dan" ~ "daniel", "kuldip" ~ "kuldeep"."""
    m = min(n, len(a), len(b))
    return m >= 3 and a[:m] == b[:m]


HONORIFICS = frozenset({"mohammad", "syed", "sheikh", "shaik"})


def _alias_variants(tokens: list[str]) -> set[str]:
    """Looser keys for a Cricsheet alias: no spaces, reversed, short particles dropped."""
    out = {"".join(tokens), "".join(reversed(tokens))}
    if len(tokens) == 3 and len(tokens[1]) <= 3:  # "mujeeb ur rahman" -> "mujeebrahman"
        out.add(tokens[0] + tokens[2])
    return out


def _auction_variants(tokens: list[str]) -> list[list[str]]:
    """Forms of an auction-list name to try: as given, without a leading initial or
    honorific ("N. Tilak Varma", "Mohd. Arshad Khan"), without middle names."""
    forms = [tokens]
    if len(tokens) >= 3 and (len(tokens[0]) == 1 or tokens[0] in HONORIFICS):
        forms.append(tokens[1:])
    forms += [[f[0], f[-1]] for f in list(forms) if len(f) >= 3 and len(f[0]) > 1]
    return forms


class _AliasIndex:
    """Lookups from names to the Cricsheet IDs of players in the league data."""

    def __init__(self, register: pd.DataFrame, ds: Dataset):
        players = ds.players.set_index("player_id")
        self.players = players
        aliases = register[register["identifier"].isin(set(players.index))]
        aliases = pd.concat(
            [aliases,
             ds.players[["player_id", "name"]].rename(columns={"player_id": "identifier"})],
            ignore_index=True,
        )
        self.split = {pid: parts for pid, n in players["name"].items()
                      if (parts := _split_cricsheet(n))}
        self.by_alias: dict[str, set[str]] = {}
        self.by_variant: dict[str, set[str]] = {}
        self.full_given: dict[str, set[str]] = {}  # given names known in full ("rohit")
        self.alias_tokens: dict[str, set[str]] = {}
        for pid, name in zip(aliases["identifier"], aliases["name"], strict=True):
            toks = normalise(name)
            if not toks:
                continue
            self.by_alias.setdefault(" ".join(toks), set()).add(pid)
            for v in _alias_variants(toks):
                self.by_variant.setdefault(v, set()).add(pid)
            self.alias_tokens.setdefault(pid, set()).update(toks)
            first_word = str(name).split()[0]
            surname = self.split.get(pid, (None, None))[1]
            # "Rohit Sharma" names RG Sharma's given name; "Gowtham K" and "RJW Topley" don't.
            if (len(toks) >= 2 and not first_word.isupper() and len(toks[0]) >= 3
                    and " ".join(toks[1:]) == surname):
                self.full_given.setdefault(pid, set()).add(toks[0])
        self.by_surname: dict[str, list[tuple[str, str]]] = {}
        for pid, (initials, surname) in self.split.items():
            self.by_surname.setdefault(surname, []).append((pid, initials))

    def _initials_agree(self, pid: str, tokens: list[str]) -> bool:
        """'Craig Overton' cannot be 'J Overton', whatever an alias list says."""
        parts = self.split.get(pid)
        return parts is None or tokens[0][0] in parts[0]

    def _given_agrees(self, pid: str, given: str) -> bool:
        known = self.full_given.get(pid)
        return not known or any(_prefix_match(given, g) for g in known)

    def candidates(self, tokens: list[str]) -> list[tuple[str, str]]:
        if not tokens:
            return []
        hits = [p for p in self.by_alias.get(" ".join(tokens), ())
                if self._initials_agree(p, tokens)]
        if hits:
            return [(h, "alias") for h in sorted(hits)]
        hits = {
            p for form in _auction_variants(tokens)
            for key in ("".join(form), "".join(reversed(form)))
            for p in self.by_variant.get(key, ())
            if self._initials_agree(p, form)
        }
        if hits:
            return [(h, "alias_variant") for h in sorted(hits)]
        if len(tokens) < 2:
            return []
        for n in range(len(tokens) - 1, 0, -1):  # longest surname first ("de villiers")
            hits = [
                pid for pid, initials in self.by_surname.get(" ".join(tokens[-n:]), [])
                if initials[0] == tokens[0][0] and self._given_agrees(pid, tokens[0])
            ]
            if hits:
                return [(h, "initials") for h in hits]
        given, last = tokens[0], tokens[-1]
        return [
            (pid, "reversed") for pid, initials in self.by_surname.get(given, [])
            if last[0] in initials
            and (pid not in self.full_given
                 or any(_prefix_match(last, t) for t in self.alias_tokens.get(pid, ())))
        ]


def link_players(
    auctions: pd.DataFrame,
    ds: Dataset,
    register: pd.DataFrame,
    overrides: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Link every (auction season, auction-list player) to a Cricsheet ID where possible.

    Within one auction a Cricsheet ID is given to at most one player: when several names
    claim it, the strongest method wins, then the closest career; a remaining tie leaves
    all of them unlinked. (Across seasons the same person may carry different source IDs,
    so one Cricsheet ID can appear in several seasons.)
    """
    players = ds.players.set_index("player_id")
    known_ids = set(players.index)

    index = _AliasIndex(register, ds)

    override_map: dict[tuple[str, str, str], str] = {}
    if overrides is not None and not overrides.empty:
        for o in overrides.itertuples(index=False):
            override_map[(o.key, o.auction_season, o.source_player_id)] = o.cricsheet_id

    def override(key: str, season: int, sp: str) -> str | None:
        """Most specific matching override: (season, ID), then ID, then season, then name."""
        for k in ((key, str(season), sp), (key, "", sp), (key, str(season), ""), (key, "", "")):
            if k in override_map:
                return override_map[k]
        return None

    def candidates(tokens: list[str], season: int, sp: str) -> list[tuple[str, str]]:
        key = " ".join(tokens)
        forced = override(key, season, sp)
        if forced is not None:
            return [(forced, "override")] if forced else []
        return index.candidates(tokens)

    entries = auctions[["auction_season", "source_player_id", "player_name"]].copy()
    entries["source_player_id"] = entries["source_player_id"].astype(str)
    entries = entries.drop_duplicates(["auction_season", "source_player_id"])

    rows = []
    for season, group in entries.groupby("auction_season"):
        claims = []  # (rank, distance, source_player_id, cid, method)
        status: dict[str, str] = {}
        for rec in group.itertuples(index=False):
            tokens = normalise(rec.player_name)
            key = " ".join(tokens)
            cands = candidates(tokens, int(season), rec.source_player_id)
            if not cands:
                status[rec.source_player_id] = (
                    "override_unlinked"
                    if override(key, int(season), rec.source_player_id) == ""
                    else "no_ipl_record"
                )
                continue
            for cid, method in cands:
                if cid not in known_ids:
                    log.warning("Override for %r points to unknown ID %s", rec.player_name, cid)
                    status[rec.source_player_id] = "override_unknown_id"
                    continue
                dist = _career_distance(players.loc[cid], int(season))
                claims.append((METHOD_RANK[method], dist, rec.source_player_id, cid, method))

        assigned: dict[str, tuple[str, str]] = {}
        taken: set[str] = set()
        claims.sort()
        i = 0
        while i < len(claims):
            rank, dist = claims[i][:2]
            j = i
            while j < len(claims) and claims[j][:2] == (rank, dist):
                j += 1
            tier = [c for c in claims[i:j] if c[2] not in assigned and c[3] not in taken]
            per_person: dict[str, set[str]] = {}
            per_id: dict[str, set[str]] = {}
            for _, _, sp, cid, _ in tier:
                per_person.setdefault(sp, set()).add(cid)
                per_id.setdefault(cid, set()).add(sp)
            for _, _, sp, cid, method in tier:
                if len(per_person[sp]) == 1 and len(per_id[cid]) == 1:
                    assigned[sp] = (cid, method)
                    taken.add(cid)
                else:
                    status.setdefault(sp, "ambiguous")
            i = j

        for rec in group.itertuples(index=False):
            sp = rec.source_player_id
            cid, method = assigned.get(sp, (None, status.get(sp, "ambiguous")))
            rows.append({
                "auction_season": int(season),
                "source_player_id": sp,
                "player_name": rec.player_name,
                "cricsheet_id": cid,
                "cricsheet_name": players.at[cid, "name"] if cid else None,
                "link_method": method,
            })
    return pd.DataFrame(rows, columns=LINK_COLUMNS)


def _career_distance(row: pd.Series, season: int) -> int:
    """0 if the player was active up to the season before this auction, else years away."""
    if row["first_season"] <= season <= row["last_season"] + 1:
        return 0
    return int(min(abs(season - row["first_season"]), abs(season - row["last_season"] - 1)))


def build_links(ds: Dataset, auctions_path: Path | None = None,
                out: Path | None = None) -> pd.DataFrame:
    """Link the saved auction CSV to ``ds`` and write ``player_links.csv`` next to it."""
    path = auctions_path or config.AUCTION_DIR / "ipl_auction_outcomes.csv"
    if not path.exists():
        raise FileNotFoundError(f"No auction data at {path}. Run `auctioniq auction-data` first.")
    auctions = pd.read_csv(path, dtype={"source_player_id": str})
    links = link_players(auctions, ds, load_register(), load_overrides())
    out = out or path.parent / "player_links.csv"
    links.to_csv(out, index=False)
    return links


def load_links(path: Path | None = None) -> pd.DataFrame:
    path = path or config.AUCTION_DIR / "player_links.csv"
    if not path.exists():
        raise FileNotFoundError(f"No player links at {path}. Run `auctioniq link` first.")
    return pd.read_csv(path, dtype={"source_player_id": str, "cricsheet_id": str})
