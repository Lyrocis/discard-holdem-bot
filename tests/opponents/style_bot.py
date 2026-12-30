"""
Configurable sparring opponents for Discard Hold'em, used only for testing.

Each style is a small set of thresholds on hand equity. They are deliberately
simple and imperfect: the point is to face the bot with different kinds of
mistakes (too tight, too loose, too aggressive, folding too much) and with
one opponent that changes its play when it notices how it is being attacked.

A style is started through a one-line wrapper, e.g. aggressive.py.
"""

import json
import os
import random
import sys

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "mccfr_bot"))

import pokerlib as pl      # noqa: E402

#            open  call+  bet   raise bluff: flop turn river
STYLES = {
    "tight_passive":  dict(open=0.55, margin=0.15, bet=0.80, rz=0.95, bluff=(0.00, 0.00, 0.00)),
    "loose_caller":   dict(open=0.30, margin=-0.15, bet=0.75, rz=0.93, bluff=(0.00, 0.00, 0.00)),
    "aggressive":     dict(open=0.15, margin=0.00, bet=0.55, rz=0.80, bluff=(0.35, 0.35, 0.35)),
    "overfolder":     dict(open=0.35, margin=0.25, bet=0.70, rz=0.92, bluff=(0.10, 0.10, 0.10)),
    "turn_barreler":  dict(open=0.25, margin=0.05, bet=0.65, rz=0.90, bluff=(0.15, 0.60, 0.15)),
    "river_bluffer":  dict(open=0.25, margin=0.05, bet=0.65, rz=0.90, bluff=(0.10, 0.10, 0.55)),
    # Starts by folding a lot; calls much lighter once the other bot bets too often.
    "adaptive":       dict(open=0.30, margin=0.22, bet=0.68, rz=0.90, bluff=(0.12, 0.12, 0.12)),
}


def run(style):
    cfg = dict(STYLES[style])
    rng = random.Random()
    with open(os.path.join(ROOT, "mccfr_bot", "tables", "preflop.json")) as f:
        pre = json.load(f)
    st = {"hole3": [], "hole": [], "opp_discard": None, "range": None, "eq": {},
          "opp_bets": 0, "opp_chances": 0}

    def equity(street, board):
        if street in st["eq"]:
            return st["eq"][street]
        if street == "flop" and len(st["hole"]) == 3:
            e = max(pl.flop_keep_equities(st["hole3"], board[:3], 120, rng))
        else:
            if st["range"] is None:
                st["range"] = pl.build_opp_range(st["hole3"], board[:3], st["opp_discard"])
            rng_list, unseen = st["range"]
            e = (pl.turn_equity(st["hole"], board[:4], rng_list, unseen, rng, max_pairs=250)
                 if street == "turn" else pl.river_strength(st["hole"], board[:5], rng_list))
        st["eq"][street] = e
        return e

    def raise_to(req, amount):
        return {"type": "action", "action": "raise",
                "amount": int(max(req["min_raise"], min(req["max_raise"], amount)))}

    def act(req):
        legal = req["legal_actions"]
        to_call, pot = req["to_call"], req["pot"]
        can_raise = "raise" in legal
        street = req["street"]
        margin = cfg["margin"]
        if style == "adaptive" and st["opp_chances"] >= 25:
            freq = st["opp_bets"] / float(st["opp_chances"])
            margin = -0.10 if freq > 0.42 else 0.05 if freq > 0.34 else 0.22
        if street == "preflop":
            p = pl.percentile(pl.preflop_strength(st["hole3"], pre["e2"], pre["weights"]),
                              pre["quantiles"])
            if to_call <= 0:
                return raise_to(req, 8) if can_raise and p > 0.75 else {"type": "action", "action": "check"}
            if can_raise and p > 0.90 and req["opp_bet"] < 60:
                return raise_to(req, 3 * req["opp_bet"])
            need = cfg["open"] + (0.25 if req["opp_bet"] > 8 else 0.0) + (0.3 if req["opp_bet"] > 30 else 0.0)
            if p >= min(need + max(margin, 0), 0.97):
                if can_raise and req["opp_bet"] <= 2 and p >= cfg["open"] + 0.1:
                    return raise_to(req, 6)
                return {"type": "action", "action": "call"}
            return {"type": "action", "action": "fold"}
        board = pl.cards_to_ids(req["board"])
        eq = equity(street, board)
        si = ("flop", "turn", "river").index(street)
        if to_call <= 0:
            if can_raise and (eq >= cfg["bet"] or (eq < 0.35 and rng.random() < cfg["bluff"][si])):
                return raise_to(req, int(pot * (0.9 if eq > 0.85 else 0.6)))
            return {"type": "action", "action": "check"}
        odds = to_call / float(pot + to_call)
        if can_raise and eq >= cfg["rz"]:
            return raise_to(req, req["opp_bet"] + pot + to_call)
        if eq >= odds + 0.12 + margin:
            return {"type": "action", "action": "call"}
        return {"type": "action", "action": "fold"}

    for line in sys.stdin:
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        t = msg.get("type")
        try:
            if t == "new_hand":
                st.update(hole3=pl.cards_to_ids(msg["hole_cards"]), opp_discard=None, range=None, eq={})
                st["hole"] = list(st["hole3"])
                continue
            if t == "discard_result":
                st["hole"] = pl.cards_to_ids(msg["hole_cards"])
                od = msg.get("opp_discard")
                st["opp_discard"] = pl.CARD_ID.get(od)
                continue
            if t == "hand_result":
                for h in msg.get("history") or ():
                    if h.get("actor") == "opp" and h.get("street") != "preflop":
                        st["opp_chances"] += 1
                        st["opp_bets"] += h.get("action") == "raise"
                continue
            if t == "match_end":
                break
            if t == "action_request":
                try:
                    reply = act(msg)
                except Exception:
                    reply = {"type": "action",
                             "action": "check" if "check" in msg["legal_actions"] else "fold"}
            elif t == "discard_request":
                cards = msg["hole_cards"]
                try:
                    eqs = pl.flop_keep_equities(pl.cards_to_ids(cards), pl.cards_to_ids(msg["board"])[:3], 200, rng)
                    reply = {"type": "discard", "card": cards[max(range(3), key=lambda i: eqs[i])]}
                except Exception:
                    reply = {"type": "discard", "card": cards[0]}
            else:
                continue
        except Exception:
            continue
        sys.stdout.write(json.dumps(reply) + "\n")
        sys.stdout.flush()
