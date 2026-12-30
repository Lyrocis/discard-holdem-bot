"""
Checks bot.py without the engine: the lock, legal replies, and discard reading.

    python3 tests/test_bot.py
"""

import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "mccfr_bot"))

import pokerlib as pl      # noqa: E402
import bot as botmod       # noqa: E402


def new_hand(b, hand_id, seat, cards):
    b.on_new_hand({"type": "new_hand", "hand_id": hand_id, "seat": seat,
                   "hole_cards": cards, "stack": 200, "opp_stack": 200})


def test_lock():
    # The lock is switched off in the shipped bot; nothing may lock by default.
    assert botmod.LOCK_ENABLED is False
    b = botmod.Bot()
    b.on_init({"type": "init", "total_hands": 200, "time_bank_ms": 30000})
    b.net = 5000
    new_hand(b, 101, "button", ["As", "Ad", "Kh"])
    assert not b.locked, "the lock must stay off unless LOCK_ENABLED is set"
    # The rule itself is still tested, with the switch turned on for this test only.
    botmod.LOCK_ENABLED = True
    try:
        _lock_rule()
    finally:
        botmod.LOCK_ENABLED = False


def _lock_rule():
    # Stage 1 leg: 200 hands, cap 400.
    b = botmod.Bot()
    b.on_init({"type": "init", "total_hands": 200, "time_bank_ms": 30000})
    assert b.cap == 400
    new_hand(b, 101, "button", ["As", "Ad", "Kh"])
    assert not b.locked
    # 100 hands left from hand 101 on the button: 50 buttons + 50 big blinds = 150 chips.
    b.net = 800 + 149
    new_hand(b, 101, "button", ["As", "Ad", "Kh"])
    assert not b.locked, "one chip short of twice the cap must not lock"
    b.net = 800 + 150
    new_hand(b, 101, "button", ["As", "Ad", "Kh"])
    assert b.locked
    # Locked: fold aces to the blind, check when it is free.
    req = {"type": "action_request", "hand_id": 101, "street": "preflop", "board": [], "pot": 3,
           "my_bet": 1, "opp_bet": 2, "to_call": 1, "my_stack": 199, "opp_stack": 198,
           "legal_actions": ["fold", "call", "raise"], "min_raise": 4, "max_raise": 200,
           "raises_left": 3, "history": [], "time_left_ms": 30000}
    assert b.act(req)["action"] == "fold"
    req2 = dict(req, my_bet=2, to_call=0, legal_actions=["check", "raise"])
    assert b.act(req2)["action"] == "check"
    # Worst case from here: lose every blind; the leg still ends at or above the cap.
    assert b.net - 150 >= 2 * b.cap

    # Stage 2 leg: 500 hands, cap 1000; last hand in the big blind costs 2.
    b = botmod.Bot()
    b.on_init({"type": "init", "total_hands": 500, "time_bank_ms": 75000})
    assert b.cap == 1000
    b.net = 2001
    new_hand(b, 500, "big_blind", ["2s", "7d", "9h"])
    assert not b.locked
    b.net = 2002
    new_hand(b, 500, "big_blind", ["2s", "7d", "9h"])
    assert b.locked
    print("lock: off by default; when enabled it switches on exactly when twice the cap is safe")


def test_legal_replies():
    """Random requests: every reply must be legal, whatever the tables say."""
    rng = random.Random(5)
    b = botmod.Bot()
    b.on_init({"type": "init", "total_hands": 200, "time_bank_ms": 30000})
    deck = list(pl.CARD_STR)
    counts = {}
    for i in range(3000):
        d = rng.sample(deck, 9)
        seat = rng.choice(["button", "big_blind"])
        new_hand(b, 1, seat, d[0:3])
        b.locked = False
        street = rng.choice(["preflop", "flop", "turn", "river"])
        nboard = {"preflop": 0, "flop": 3, "turn": 4, "river": 5}[street]
        if street in ("turn", "river"):
            b.on_discard_result({"my_discard": d[2], "opp_discard": d[8], "hole_cards": d[0:2]})
        pot0 = rng.choice([4, 12, 16, 40, 100, 180])
        stack = 200 - pot0 // 2
        opp_bet = rng.choice([0, 0, 2, pot0 // 2, pot0, min(stack, 3 * pot0), stack])
        opp_bet = min(opp_bet, stack)
        my_bet = 0
        to_call = opp_bet - my_bet
        legal = ["fold", "call"] if to_call > 0 else ["check"]
        hist = []
        if street != "preflop":
            hist.append({"street": "preflop", "actor": rng.choice(["me", "opp"]),
                         "action": "raise", "amount": pot0 // 2})
        if to_call > 0:
            hist.append({"street": street, "actor": "opp", "action": "raise", "amount": opp_bet})
        req = {"type": "action_request", "hand_id": 1, "street": street, "board": d[3:3 + nboard],
               "pot": pot0 + opp_bet, "my_bet": my_bet, "opp_bet": opp_bet, "to_call": to_call,
               "my_stack": stack, "opp_stack": stack - opp_bet, "legal_actions": legal,
               "raises_left": 3, "history": hist, "time_left_ms": 30000}
        if opp_bet < stack and rng.random() < 0.8:
            legal.append("raise")
            req["min_raise"] = min(stack, opp_bet + max(opp_bet, 2))
            req["max_raise"] = stack
        if street == "preflop":
            req.update(pot=3, my_bet=1, opp_bet=2, to_call=1, my_stack=199, opp_stack=198,
                       legal_actions=["fold", "call", "raise"], min_raise=4, max_raise=200,
                       history=[])
        r = b.act(req)
        assert r["type"] == "action" and r["action"] in req["legal_actions"], (req, r)
        if r["action"] == "raise":
            assert isinstance(r["amount"], int)
            assert req["min_raise"] <= r["amount"] <= req["max_raise"], (req, r)
        counts[r["action"]] = counts.get(r["action"], 0) + 1
    assert b.errors == 0, "bot raised %d internal errors" % b.errors
    print("legal replies: 3000 random requests, all legal, no internal errors %s" % counts)


def test_discard():
    b = botmod.Bot()
    b.on_init({"type": "init", "total_hands": 200, "time_bank_ms": 30000})
    # Problem Statement example 1: keep the flush and straight draw / keep the set.
    new_hand(b, 7, "button", ["Qh", "Jh", "4c"])
    r = b.discard({"type": "discard_request", "hand_id": 7, "hole_cards": ["Qh", "Jh", "4c"],
                   "board": ["Th", "9h", "2c"], "pot": 60, "my_stack": 170, "opp_stack": 170,
                   "time_left_ms": 30000})
    assert r == {"type": "discard", "card": "4c"}, r
    new_hand(b, 8, "big_blind", ["9s", "9d", "Kc"])
    r = b.discard({"type": "discard_request", "hand_id": 8, "hole_cards": ["9s", "9d", "Kc"],
                   "board": ["Th", "9h", "2c"], "pot": 60, "my_stack": 170, "opp_stack": 170,
                   "time_left_ms": 30000})
    assert r == {"type": "discard", "card": "Kc"}, r
    print("discard: keeps the draw (Qh Jh) and the set (9s 9d) in the rulebook example")


def test_reading():
    ids = pl.cards_to_ids
    flop = ids(["Ah", "7d", "2s"])
    mine = ids(["Ks", "Kd", "3c"])
    rng_list, unseen = pl.build_opp_range(mine, flop, pl.CARD_ID["Qs"])
    w = {(a, b): x for a, b, x in rng_list}

    def weight(c1, c2):
        a, b = sorted(ids([c1, c2]))
        return w[(a, b)]

    assert len(unseen) == 45 and len(rng_list) == 990
    assert weight("Ac", "Kh") == 1.0      # ace-king: the queen is the card to throw away
    assert weight("Ac", "Td") < 1.0       # with ace-ten-queen the ten would have gone, not the queen
    assert weight("7h", "7c") == 1.0      # a set
    assert weight("4c", "5d") == 1.0      # wheel draw: fits throwing a queen away
    assert weight("9c", "Td") < 1.0       # ten high: a queen would have been kept
    assert weight("8c", "4d") < 1.0
    full = sum(1 for x in w.values() if x == 1.0)
    print("discard reading: %d of 990 holdings fit a queen discard on Ah 7d 2s" % full)

    # The read moves equity: kings look weaker once the opponent's range is filtered.
    board = flop + ids(["9c", "4h"])
    plain, _ = pl.build_opp_range(mine, flop, None)
    plain = [(a, b, x) for a, b, x in plain if pl.CARD_ID["Qs"] not in (a, b)]
    keep = ids(["Ks", "Kd"])
    e_plain = pl.river_strength(keep, board, plain)
    e_read = pl.river_strength(keep, board, rng_list)
    assert e_read < e_plain
    print("river strength of KK on Ah 7d 2s 9c 4h: %.3f vs any two cards, %.3f after the read"
          % (e_plain, e_read))


def test_antifold():
    """River, pot 24, the opponent bets first. Both players hold the best two of their
    three cards, as in a real hand. A minimum bet must almost never be folded to, and
    folding must rise with the bet size without becoming excessive."""
    rng = random.Random(9)
    b = botmod.Bot()
    b.on_init({"type": "init", "total_hands": 200, "time_bank_ms": 30000})
    base_hist = [{"street": "preflop", "actor": "opp", "action": "raise", "amount": 12},
                 {"street": "preflop", "actor": "me", "action": "call", "amount": 12}]
    for st in ("flop", "turn"):
        base_hist += [{"street": st, "actor": "opp", "action": "check"},
                      {"street": st, "actor": "me", "action": "check"}]
    deals = []
    for _ in range(1200):
        d = rng.sample(range(52), 11)
        mine, theirs, board = d[0:3], d[3:6], d[6:11]
        e = pl.flop_keep_equities(mine, board[:3], 200, rng)
        my_drop = max(range(3), key=lambda i: e[i])
        e = pl.flop_keep_equities(theirs, board[:3], 200, rng)
        opp_drop = max(range(3), key=lambda i: e[i])
        deals.append((mine, my_drop, theirs[opp_drop], board))
    name = pl.CARD_STR
    rates = {}
    for bet in (2, 12, 24):
        folds = 0
        for mine, my_drop, opp_discard, board in deals:
            new_hand(b, 1, "button", [name[c] for c in mine])
            b.locked = False
            b.on_discard_result({"my_discard": name[mine[my_drop]],
                                 "opp_discard": name[opp_discard],
                                 "hole_cards": [name[c] for i, c in enumerate(mine) if i != my_drop]})
            hist = base_hist + [{"street": "river", "actor": "opp", "action": "raise", "amount": bet}]
            req = {"type": "action_request", "hand_id": 1, "street": "river",
                   "board": [name[c] for c in board],
                   "pot": 24 + bet, "my_bet": 0, "opp_bet": bet, "to_call": bet, "my_stack": 188,
                   "opp_stack": 188 - bet, "legal_actions": ["fold", "call", "raise"],
                   "min_raise": 2 * bet, "max_raise": 188, "raises_left": 3, "history": hist,
                   "time_left_ms": 30000}
            if b.act(req)["action"] == "fold":
                folds += 1
        rates[bet] = folds / float(len(deals))
    print("anti-fold: folds to a river bet into a pot of 24 -> minimum bet %.0f%%, half pot %.0f%%, "
          "full pot %.0f%%" % (100 * rates[2], 100 * rates[12], 100 * rates[24]))
    assert rates[2] < 0.12, "folding too often to a minimum bet"
    assert rates[2] < rates[12] <= rates[24] + 0.05
    assert rates[24] < 0.70, "folding too often to a pot-sized bet"


def test_opponent_model():
    from opponent import OpponentModel
    m = OpponentModel()
    assert m.call_lighter() == m.fold_more() == m.station() == m.over_folder() == 0.0, \
        "a fresh model must not change anything"
    assert m.shove_range(0.35) == 0.35

    def result(history, seat_net=0, opp_cards=None, board=()):
        return {"type": "hand_result", "result": "showdown" if opp_cards else "fold",
                "net": seat_net, "board": list(board), "opp_hole_cards": opp_cards,
                "history": history}

    # An opponent who goes all-in before the flop every hand.
    m = OpponentModel()
    for _ in range(30):
        m.observe(result([{"street": "preflop", "actor": "opp", "action": "raise", "amount": 200},
                          {"street": "preflop", "actor": "me", "action": "fold"}]), "big_blind")
    assert m.shove.value() > 0.75 and m.shove_range(0.35) > 0.9

    # An opponent who calls every bet after the flop and never bets.
    m = OpponentModel()
    hand = [{"street": "preflop", "actor": "me", "action": "raise", "amount": 6},
            {"street": "preflop", "actor": "opp", "action": "call", "amount": 6},
            {"street": "flop", "actor": "opp", "action": "check"},
            {"street": "flop", "actor": "me", "action": "raise", "amount": 6},
            {"street": "flop", "actor": "opp", "action": "call", "amount": 6}]
    for _ in range(30):
        m.observe(result(hand), "button")
    assert m.station() > 0.8 and m.over_folder() == 0.0 and m.call_lighter() == 0.0

    # An opponent who bets and then shows down rubbish.
    m = OpponentModel()
    hand = [{"street": "preflop", "actor": "me", "action": "call", "amount": 2},
            {"street": "preflop", "actor": "opp", "action": "check"},
            {"street": "river", "actor": "opp", "action": "raise", "amount": 4},
            {"street": "river", "actor": "me", "action": "call", "amount": 4}]
    for _ in range(12):
        m.observe(result(hand, opp_cards=["7c", "2d"], board=["As", "Kh", "9d", "5s", "3h"]),
                  "button")
    assert m.call_lighter() > 0.5 and m.fold_more() == 0.0
    print("opponent model: neutral at the start; detects a shover, a calling station and a bluffer")


def test_river_value_fold():
    """The river-calling fix: off at the start and against weak river bettors, on against
    opponents whose river bets are shown to be strong, and never against small bets."""
    from opponent import OpponentModel
    hist = [{"street": "preflop", "actor": "me", "action": "call", "amount": 2},
            {"street": "preflop", "actor": "opp", "action": "check"},
            {"street": "river", "actor": "opp", "action": "raise", "amount": 4},
            {"street": "river", "actor": "me", "action": "call", "amount": 4}]
    board = ["As", "Kh", "9d", "5s", "3h"]

    def shown(cards):
        return {"type": "hand_result", "result": "showdown", "net": 0, "board": board,
                "opp_hole_cards": cards, "history": hist}

    m = OpponentModel()
    assert m.river_value() == 0.0
    for _ in range(20):
        m.observe(shown(["7c", "2d"]), "button")
    assert m.river_value() == 0.0, "weak river bets must not switch the rule on"
    strong = OpponentModel()
    for _ in range(12):
        strong.observe(shown(["Ad", "Ac"]), "button")
    assert strong.river_value() > 0.9

    # In play: the same marginal river call is folded only against the strong river bettor,
    # and a small bet is still called.
    def river_req(bet):
        h = [{"street": "preflop", "actor": "opp", "action": "raise", "amount": 12},
             {"street": "preflop", "actor": "me", "action": "call", "amount": 12},
             {"street": "flop", "actor": "opp", "action": "check"},
             {"street": "flop", "actor": "me", "action": "check"},
             {"street": "turn", "actor": "opp", "action": "check"},
             {"street": "turn", "actor": "me", "action": "check"},
             {"street": "river", "actor": "opp", "action": "raise", "amount": bet}]
        return {"type": "action_request", "hand_id": 1, "street": "river", "pot": 24 + bet,
                "board": ["Qs", "8d", "4c", "2h", "Jd"], "my_bet": 0, "opp_bet": bet,
                "to_call": bet, "my_stack": 188, "opp_stack": 188 - bet,
                "legal_actions": ["fold", "call", "raise"], "min_raise": 2 * bet,
                "max_raise": 188, "raises_left": 3, "history": h, "time_left_ms": 30000}

    def calls(model, bet, n=300):
        b = botmod.Bot()
        b.on_init({"type": "init", "total_hands": 200, "time_bank_ms": 30000})
        b.opp = model
        count = 0
        for _ in range(n):
            new_hand(b, 1, "button", ["Qh", "6c", "3d"])          # a pair of queens, weak kicker
            b.on_discard_result({"my_discard": "3d", "opp_discard": "9c",
                                 "hole_cards": ["Qh", "6c"]})
            count += b.act(river_req(bet))["action"] != "fold"
        return count / float(n)

    neutral, versus_strong = calls(OpponentModel(), 24), calls(strong, 24)
    small = calls(strong, 3)
    print("river fix: pot-sized river bet called %.0f%% neutral, %.0f%% vs a strong river "
          "bettor; a small bet vs the same opponent called %.0f%%"
          % (100 * neutral, 100 * versus_strong, 100 * small))
    assert versus_strong <= neutral
    assert small >= 0.9, "small river bets must still be called"


def test_reraise_fix():
    """Facing a re-raise, a middle-strength hand folds more often with the fix on."""
    assert botmod.RERAISE_FIX is True

    def continue_rate(fix, cards, n=200):
        old = botmod.RERAISE_FIX
        botmod.RERAISE_FIX = fix
        try:
            b = botmod.Bot()
            b.on_init({"type": "init", "total_hands": 200, "time_bank_ms": 30000})
            count = 0
            for _ in range(n):
                new_hand(b, 1, "button", cards)
                req = {"type": "action_request", "hand_id": 1, "street": "preflop", "board": [],
                       "pot": 24, "my_bet": 6, "opp_bet": 18, "to_call": 12, "my_stack": 194,
                       "opp_stack": 182, "legal_actions": ["fold", "call", "raise"],
                       "min_raise": 30, "max_raise": 200, "raises_left": 2,
                       "history": [{"street": "preflop", "actor": "me", "action": "raise", "amount": 6},
                                   {"street": "preflop", "actor": "opp", "action": "raise", "amount": 18}],
                       "time_left_ms": 30000}
                count += b.act(req)["action"] != "fold"
            return count / float(n)
        finally:
            botmod.RERAISE_FIX = old

    strong = ["As", "Ad", "Kh"]
    middle = ["Ac", "6h", "5s"]                  # continued before the fix, folds after
    assert continue_rate(True, strong) == 1.0, "strong hands must still continue"
    before, after = continue_rate(False, middle), continue_rate(True, middle)
    print("re-raise fix: A-6-5 continues %.0f%% before, %.0f%% after; aces continue 100%%"
          % (100 * before, 100 * after))
    assert after < before, "the fix should fold this middle hand more often"


def test_draw_buckets():
    """Draw-aware flop and turn buckets: the draw detector, and that the shipped tables
    use them while the river keeps plain strength buckets."""
    ids = pl.cards_to_ids
    cases = [(["Ah", "Kh"], ["2h", "7h", "Jc"], True),       # flush draw
             (["9s", "8d"], ["7c", "6h", "2s"], True),       # open-ended straight draw
             (["9s", "8d"], ["Jc", "6h", "2s"], False),      # gutshot only
             (["Ah", "Kh"], ["2h", "7h", "Jh"], False),      # made flush
             (["As", "Ad"], ["7c", "2h", "9d"], False),      # overpair
             (["2c", "3d"], ["8h", "9h", "Th"], False)]      # the draw is all on the board
    for hole, board, want in cases:
        assert pl.draw_flag(ids(hole), ids(board)) == want, (hole, board)
    assert pl.NUM_MADE + len(pl.DRAW_QUANTILES) + 1 == pl.NUM_BUCKETS == 16
    b = botmod.Bot()
    for street in ("flop", "turn"):
        t = b.tables[street]
        assert t.get("edges_made") and t.get("edges_draw"), street
        assert pl.bucket2(0.99, True, t["edges_made"], t["edges_draw"]) == 15
        assert pl.bucket2(0.99, False, t["edges_made"], t["edges_draw"]) == pl.NUM_MADE - 1
    assert not b.tables["river"].get("edges_draw")
    print("draw buckets: detector correct on %d hands; flop and turn tables are draw-aware"
          % len(cases))


if __name__ == "__main__":
    test_lock()
    test_draw_buckets()
    test_opponent_model()
    test_river_value_fold()
    test_reraise_fix()
    test_antifold()
    test_discard()
    test_reading()
    test_legal_replies()
    print("ALL OK")
