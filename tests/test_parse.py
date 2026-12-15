"""Accounting rules on a hand-built match where every answer is known."""

from auctioniq.data.parse import parse_match, phase_of

from synthetic import hand_match


def test_phase_boundaries():
    assert [phase_of(o) for o in (0, 5, 6, 14, 15, 19)] == [
        "powerplay", "powerplay", "middle", "middle", "death", "death"]


def test_season_uses_first_date_year():
    m = hand_match()
    m["info"]["season"] = "2007/08"
    m["info"]["dates"] = ["2008-04-18"]
    assert parse_match(m, "x", "ipl").match["season"] == 2008


def test_match_row(hand_ds):
    m = hand_ds.matches.iloc[0]
    assert (m["winner"], m["result"], m["season"]) == ("Team A", "win", 2023)
    assert m["player_of_match_id"] == "id_A1"


def test_delivery_accounting(hand_ds):
    d = hand_ds.deliveries
    reg = d[~d["super_over"]]
    assert len(reg) == 8 + 6 + 6
    assert d["super_over"].sum() == 1
    wide = reg[reg["wides"] > 0].iloc[0]
    assert not wide["ball_faced"] and not wide["legal_ball"] and wide["bowler_runs"] == 1
    nb = reg[reg["noballs"] > 0].iloc[0]
    assert nb["ball_faced"] and not nb["legal_ball"] and nb["bowler_runs"] == 7
    lb = reg[reg["legbyes"] > 0].iloc[0]
    assert lb["bowler_runs"] == 0 and lb["legal_ball"]


def test_dismissals(hand_ds):
    w = hand_ds.dismissals.set_index("player_out")
    assert w.loc["A1", "credited_to_bowler"]
    assert not w.loc["A3", "credited_to_bowler"]  # run out
    assert w.loc["A3", "counts_as_out"]
    assert not w.loc["B1", "counts_as_out"]  # retired hurt
    assert w.loc["A2", "phase"] == "death"


def test_unknown_names_get_stable_fallback_ids():
    m = hand_match()
    del m["info"]["registry"]
    d = parse_match(m, "x", "ipl").deliveries[0]
    assert d["batter_id"] == "name:A1"
