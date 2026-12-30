#!/usr/bin/env python3
"""
Discard Hold'em bot (protocol 1.0).

  Preflop  the three two-card combinations of the hole cards are ranked and
           combined into one strength, turned into a percentile bucket, and
           looked up in an MCCFR table (tables/preflop_strategy.json). Raises
           of unusual size and opponents who have left balanced play are
           handled by equity rules: pot odds against the raiser's likely range.
  Flop,    strategy tables trained by MCCFR (tables/flop.json, turn.json,
  turn,    river.json), looked up by pot size, betting sequence and a hand
  river    strength bucket. Equity rules take over where a table has no entry.
  Discard  keep the two cards with the best simulated equity; the opponent's
           exposed discard narrows the range we give them afterwards.
  Adapt    frequencies of the opponent's play in this leg (opponent.py) shift
           calls, bluffs and value bets in bounded steps once evidence builds up.
  Lock     once the chips won in this leg, minus the blinds it would cost to
           fold every remaining hand, reach twice the tie-break cap, check or fold.

Standard library only. Nothing but protocol messages is written to stdout.
"""

import sys

sys.dont_write_bytecode = True      # the tournament filesystem is read-only

import json      # noqa: E402
from bisect import bisect_left, bisect_right      # noqa: E402
import os        # noqa: E402
import random    # noqa: E402

# Find pokerlib, opponent and riversolve next to this file however Python is started
# (from another folder, or with -I / -P, which leave the script's folder off the path).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pokerlib as pl      # noqa: E402
from opponent import OpponentModel      # noqa: E402
import riversolve      # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE_DIR = os.path.join(HERE, "tables")

# Preflop sizes (chips, raise-to) and ranges (percentile of starting hands).
OPEN_TO = 6
OPEN_MIN_PCT = 0.30         # the button raises the top 70%
LIMP_MIN_PCT = 0.08         # ... limps the next 22% and folds the rest
ISO_TO = 8
ISO_MIN_PCT = 0.70          # big blind raises over a limp
THREEBET_MIN_PCT = 0.85
FOURBET_MIN_PCT = 0.95
SHOVE_RANGE = (0.35, 0.30, 0.15)   # range given to an all-in as the 1st, 2nd, 3rd raise
SHOVER_FREQ = 0.50          # opponent all-in this often preflop: stop raising hands that fold to it
STEAL_FOLD_FREQ = 0.55      # opponent folds the big blind this often: raise every button
REALISE_IN_POSITION = 0.95  # share of raw equity a call realises after the flop
REALISE_OUT_OF_POSITION = 0.79

# Postflop.
FLOP_SAMPLES = 5000      # same as in training, so buckets mean the same thing
TURN_RIVERS = 4             # simulated rivers per opponent holding on the turn, as in training
DISCARD_SAMPLES = 1500
PURIFY_BELOW = 5            # table probabilities under 5% are treated as zero
SMALL_BET_RATIO = 0.85      # a bet this much smaller than the table's size gets the anti-fold rule
BIG_BET_RATIO = 1.20        # a bet this much bigger gets a tighter call
DEFEND_FACTOR = 0.90        # fold at most 90% of what the minimum-defence rule allows
# Turn bets that put (nearly) our whole stack at risk come from much stronger ranges than
# the discard-weighted range our equity is measured against: in 40 logged matches calls
# below 0.90 equity won about 20% where they needed about 35%. Call those only above this.
TURN_SHOVE_CALL_EQ = 0.90
TURN_SHOVE_LEFT = 50        # "whole stack": at most this many chips left behind after calling
TURN_SHOVE_MIN_ODDS = 0.25  # small bets keep the normal pot-odds logic

# Real-time river solver (riversolve.py). Experimental and switched off. In 48-match tests
# it was level with the table strategy on river hands, but against a sparring bot the bot won
# 25 matches with it on and 31 to 34 with it off, so the tables decide.
RIVER_SOLVER = False
RIVER_CLASSES = 24          # strength classes per range
RIVER_BUDGET_S = 0.045      # time for one solve
RIVER_MIN_MS_PER_HAND = 70  # skip the solver when the bank per remaining hand is below this
RIVER_RESERVE_MS = 6000     # ... or when less than this is left in total
RIVER_PURIFY = 0.08
RIVER_OWN_MISFIT = 0.03     # weight of our own holdings that do not fit our discard

# Lock. Replaying logged matches showed that locking at exactly the cap loses matches
# against close opponents (27 wins in 48 against 34 without a lock); at twice the cap
# the lock still fires against weak opponents and costs almost nothing against strong ones.
LOCK_CAP_MULTIPLE = 2.0
LOCK_ENABLED = False        # in replays the lock never won a match and cost one or two in 48
# Extra bluffing and bet sizing against opponents who fold too much. Off: against a sparring bot
# it cut the win rate from about +0.65 to +0.07 chips per hand, because that bot noticed
# the extra pot-sized bets and started calling them (its folds fell from 78% to 65%).
EXPLOIT_STRENGTH = 0.0      # 0 off, 1 full: share of the learned bluffing that is used
# Calling a re-raise: logged hands show the middle of our range loses more by calling
# than by folding, so a re-raised pot gets a lower realisation factor.
RERAISE_FIX = True
REALISE_RERAISED = 0.88
# Fold marginal river calls against opponents whose river bets are shown to be strong.
RIVER_VALUE_FOLD = True
FLOP_BARREL_AWARE = False   # fold the weakest flop calls against opponents who keep betting
OVERFOLD_BLUFF_RANK = 0.50  # against an over-folder, bet when checked to with the weaker half

# Time safety.
LOW_TIME_MS = 4000          # below this, use small samples
PANIC_TIME_MS = 800         # below this, answer without computing


def log(msg):
    try:
        sys.stderr.write(str(msg) + "\n")
    except Exception:
        pass


class Bot(object):
    def __init__(self):
        self.rng = random.Random()
        self.opp = OpponentModel()
        self.pre = None
        self.pre_nodes = None   # MCCFR preflop strategy: actions so far -> rows per bucket
        self.tables = {}        # street -> {"edges": [...], "nodes": {...}, "index": {...}}
        self.load_tables()
        # Leg state.
        self.total_hands = 200
        self.cap = 400
        self.net = 0
        self.locked = False
        self.errors = 0
        self.time_left = 30000
        # Hand state.
        self.hand_id = 0
        self.seat = "button"
        self.hole3 = []
        self.hole = []
        self.pct = 0.5
        self.flop_eqs = None
        self.flop_n = 0
        self.opp_discard = None
        self.my_discard = None
        self.river_classes = None
        self.opp_range = None
        self.unseen = None
        self.street_eq = {}
        self.street_draw = {}

    # ------------------------------------------------------------- tables

    def load_tables(self):
        try:
            with open(os.path.join(TABLE_DIR, "preflop.json")) as f:
                self.pre = json.load(f)
        except Exception as e:
            log("preflop table missing: %r" % (e,))
            self.pre = None
        try:
            with open(os.path.join(TABLE_DIR, "preflop_strategy.json")) as f:
                self.pre_nodes = json.load(f)["nodes"]
        except Exception as e:
            log("preflop strategy missing: %r" % (e,))
            self.pre_nodes = None
        for street in ("flop", "turn", "river"):
            try:
                with open(os.path.join(TABLE_DIR, street + ".json")) as f:
                    data = json.load(f)
                nodes = {k: v["s"] for k, v in data["nodes"].items()}
                index = {}
                for key, rows in nodes.items():
                    head, hist, acts = key.split(":")
                    index.setdefault((head, hist), []).append((acts, rows))
                self.tables[street] = {"edges": data["edges"], "nodes": nodes, "index": index,
                                       "ranges": data.get("ranges"),
                                       "edges_made": data.get("edges_made"),
                                       "edges_draw": data.get("edges_draw")}
            except Exception as e:
                log("%s table missing: %r" % (street, e))

    def lookup(self, street, pc, agg, hist, acts, bucket):
        """Strategy row for a node, trying close relatives when the exact node was not trained.
        Returns (action letters, probabilities) or None."""
        table = self.tables.get(street)
        if table is None:
            return None
        rows = table["nodes"].get(pl.node_key(pc, agg, hist, acts))
        if rows is not None and rows[bucket] is not None:
            return acts, rows[bucket]
        index = table["index"]
        aggs = [agg] + [a for a in (0, 2, 1) if a != agg]
        for dpc in (0, -1, 1):          # only neighbouring pot sizes are comparable
            c = pc + dpc
            if c < 0 or c > len(pl.POT_EDGES):
                continue
            for a in aggs:
                cands = index.get(("%d%d" % (c, a), hist))
                if not cands:
                    continue
                best = None
                for cand_acts, cand_rows in cands:
                    if cand_rows[bucket] is None:
                        continue
                    score = len(set(cand_acts) & set(acts))
                    if best is None or score > best[0]:
                        best = (score, cand_acts, cand_rows[bucket])
                if best is not None:
                    return best[1], best[2]
        return None

    # ------------------------------------------------------------ messages

    def on_init(self, msg):
        self.total_hands = int(msg.get("total_hands", 200))
        # Tie-break cap per match: 400 in Stage 1 (200 hands a leg), 1000 in Stage 2 (500).
        self.cap = {200: 400, 500: 1000}.get(self.total_hands, 2 * self.total_hands)
        self.time_left = int(msg.get("time_bank_ms", 30000))
        self.net = 0
        self.locked = False
        self.opp = OpponentModel()

    def on_new_hand(self, msg):
        self.hand_id = int(msg.get("hand_id", self.hand_id + 1))
        self.seat = msg.get("seat", "button")
        self.hole3 = pl.cards_to_ids(msg["hole_cards"])
        self.hole = list(self.hole3)
        self.flop_eqs = None
        self.flop_n = 0
        self.opp_discard = None
        self.my_discard = None
        self.river_classes = None
        self.opp_range = None
        self.unseen = None
        self.street_eq = {}
        self.street_draw = {}
        self.pct = 0.5
        if self.pre is not None:
            s = pl.preflop_strength(self.hole3, self.pre["e2"], self.pre["weights"])
            self.pct = pl.percentile(s, self.pre["quantiles"])
        self.update_lock()

    def update_lock(self):
        """Lock when folding every remaining hand still leaves LOCK_CAP_MULTIPLE times
        the cap won in this leg. The margin above the cap is there because the other leg
        replays these deals with the cards swapped: a leg won by a lot through good cards
        is usually mirrored by a losing leg, and a locked leg can no longer make up for it."""
        if self.locked:
            return
        left = self.total_hands - self.hand_id + 1          # hands still to play, this one included
        if left <= 0:
            return
        # Seats alternate: folding costs 1 chip on the button and at most 2 in the big blind.
        mine_first = 1 if self.seat == "button" else 2
        other = 3 - mine_first
        cost = ((left + 1) // 2) * mine_first + (left // 2) * other
        if LOCK_ENABLED and self.net - cost >= LOCK_CAP_MULTIPLE * self.cap:
            self.locked = True
            log("hand %d: locked with net %+d (cost to fold out %d, cap %d)"
                % (self.hand_id, self.net, cost, self.cap))

    def on_discard_result(self, msg):
        try:
            self.hole = pl.cards_to_ids(msg["hole_cards"])
            od = msg.get("opp_discard")
            self.opp_discard = pl.CARD_ID[od] if od in pl.CARD_ID else None
            md = msg.get("my_discard")
            self.my_discard = pl.CARD_ID[md] if md in pl.CARD_ID else None
        except Exception as e:
            log("discard_result: %r" % (e,))

    def on_hand_result(self, msg):
        try:
            self.net += int(msg.get("net", 0))
        except Exception:
            pass
        try:
            self.opp.observe(msg, self.seat)
        except Exception as e:
            log("opponent model: %r" % (e,))

    # -------------------------------------------------------------- preflop

    def eq_vs_top(self, q):
        """Equity of my hand against the top fraction q of the opponent's starting hands."""
        m = self.pre["matrix"]
        bins = self.pre["bins"]
        i = min(bins - 1, int(self.pct * bins))
        lo = (1.0 - q) * bins
        num = den = 0.0
        for j in range(bins):
            w = (j + 1) - max(j, lo)
            if w <= 0:
                continue
            num += w * m[i][j]
            den += w
        return num / den if den > 0 else 0.5

    def preflop(self, req):
        reply = self.preflop_table(req)
        if reply is not None:
            return reply
        return self.preflop_rules(req)

    def preflop_table(self, req):
        # The table decides our first action. Facing a raise the equity rules decide:
        # they scored the same in testing and fold about half as often.
        if any(h.get("street") == "preflop" and h.get("action") == "raise"
               for h in req.get("history", ())):
            return None
        return self.preflop_table_lookup(req)

    def preflop_table_lookup(self, req):
        """Preflop action from the MCCFR table, or None when the spot is outside it:
        a raise of an unusual size, an untrained row, or an opponent the model has
        found to shove, re-raise or fold far more than a balanced player."""
        if self.pre_nodes is None:
            return None
        opp = self.opp
        me = 1 if self.seat == "button" else 0
        hist = ""
        for h in req.get("history", ()):
            if h.get("street") != "preflop":
                continue
            act = h.get("action")
            if act == "raise":
                hist += "a" if h.get("amount", 0) >= pl.ALLIN_FRAC * pl.STACK else "r"
            elif act == "call":
                hist += "c"
            else:
                return None
        node = self.pre_nodes.get(hist)
        if node is None:
            return None
        if hist == "":
            if opp.shove.value() >= SHOVER_FREQ or opp.fold_to_open.value() >= STEAL_FOLD_FREQ:
                return None
        elif hist.endswith("a"):
            default = SHOVE_RANGE[min(sum(1 for a in hist if a in "ra"), 3) - 1]
            if opp.shove_range(default) > default + 0.05:
                return None
        elif hist.endswith("r"):
            model = pl.preflop_bets(hist)[1 - me]
            if not 0.70 <= req["opp_bet"] / float(model) <= 1.45:
                return None
            if hist in ("rr", "crr") and opp.threebet.value() > 0.30:
                return None
        row = node["s"][pl.preflop_bucket(self.pct)]
        if row is None:
            return None
        letter = self.pick_plain(node["a"], row)
        legal = req["legal_actions"]
        if letter == "f":
            return {"type": "action", "action": "fold" if "fold" in legal else "check"}
        if letter in ("c", "x"):
            return self.passive(req)
        if "raise" not in legal:
            return self.passive(req)
        if letter == "a":
            return self.raise_to(req, req["max_raise"])
        target = pl.preflop_bets(hist + "r")[me]
        if hist.endswith("r"):                       # re-raise: keep the multiple of their real bet
            target = int(round(target * req["opp_bet"] / float(pl.preflop_bets(hist)[1 - me])))
        return self.raise_to(req, target)

    def pick_plain(self, acts, probs):
        weights = [w if w >= PURIFY_BELOW else 0 for w in probs]
        total = sum(weights)
        if total <= 0:
            weights, total = list(probs), sum(probs)
        x = self.rng.random() * total
        for a, w in zip(acts, weights):
            x -= w
            if x <= 0 and w > 0:
                return a
        return acts[-1]

    def preflop_rules(self, req):
        """Equity rules: pot odds against the raiser's estimated range."""
        legal = req["legal_actions"]
        to_call = req["to_call"]
        pot = req["pot"]
        p = self.pct
        can_raise = "raise" in legal
        raises = [h for h in req.get("history", ())
                  if h.get("street") == "preflop" and h.get("action") == "raise"]
        in_position = self.seat == "button"

        if to_call <= 0:                                   # big blind after a limp
            if can_raise and p >= ISO_MIN_PCT:
                return self.raise_to(req, ISO_TO)
            return {"type": "action", "action": "check"}

        if not raises:                                     # button, first to act
            shove = self.opp.shove.value()
            if shove >= SHOVER_FREQ:
                # They go all-in over most raises: enter only with hands that call it.
                if can_raise and self.eq_vs_top(self.opp.shove_range(0.0)) >= 0.52:
                    return self.raise_to(req, OPEN_TO)
                return {"type": "action", "action": "fold"}
            if can_raise and self.opp.fold_to_open.value() >= STEAL_FOLD_FREQ:
                return self.raise_to(req, OPEN_TO)         # they give up the blind too often
            if can_raise and p >= OPEN_MIN_PCT:
                return self.raise_to(req, OPEN_TO)
            if p >= LIMP_MIN_PCT:
                return {"type": "action", "action": "call"}
            return {"type": "action", "action": "fold"}

        # Facing a raise. Estimate the raiser's range from how many raises there
        # have been and how big this one is.
        level = len(raises)
        size = req["opp_bet"]
        shove = size >= pl.ALLIN_FRAC * pl.STACK
        if shove:
            # An all-in is faced most often against opponents who shove a lot, so the
            # range assumed here is wider than for an ordinary raise of that level.
            q = self.opp.shove_range(SHOVE_RANGE[min(level, 3) - 1])
        elif level == 1:
            if in_position:                                # we limped, the big blind raised
                q = 0.35 if size <= 10 else 0.25 if size <= 24 else 0.15
            else:                                          # the button opened
                q = 0.70 if size <= 8 else 0.50 if size <= 16 else 0.30 if size <= 40 else 0.15
                # Scale by how often this opponent really opens (0.70 is the assumption).
                q = min(1.0, q * max(0.5, min(1.43, self.opp.open.value() / 0.70)))
        elif level == 2:
            q = 0.18 if size <= 30 else 0.12 if size <= 70 else 0.07
            if RERAISE_FIX:
                # Scale by how often this opponent really re-raises (0.15 is the assumption):
                # wider against frequent re-raisers, narrower against those who rarely do.
                q = min(1.0, max(0.05, q * self.opp.threebet.value() / 0.15))
            else:
                q = max(q, min(1.0, 0.9 * self.opp.threebet.value()))
        else:
            q = 0.07
        e = self.eq_vs_top(q)
        odds = to_call / float(pot + to_call)
        all_in_call = shove or to_call >= req["my_stack"]

        if can_raise and not all_in_call:
            if level == 1 and p >= THREEBET_MIN_PCT and e >= 0.52:
                return self.raise_to(req, int(round(3.3 * size)))
            if level == 2 and p >= FOURBET_MIN_PCT and e >= 0.55:
                return self.raise_to(req, int(round(2.5 * size)))

        if all_in_call:
            need = odds + 0.02
            have = e
        else:
            need = odds
            have = e * (REALISE_IN_POSITION if in_position else REALISE_OUT_OF_POSITION)
            if RERAISE_FIX and level >= 2:
                have = e * REALISE_RERAISED
        if have >= need or (to_call <= 2 and odds <= 0.25):
            return {"type": "action", "action": "call"}
        return {"type": "action", "action": "fold"}

    # ------------------------------------------------------------- postflop

    def samples(self, n):
        if self.time_left < LOW_TIME_MS:
            return max(30, n // 8)
        return n

    def flop_equities(self, flop, n):
        """Equity of each keep on the flop; more samples are added to what is already known."""
        n = self.samples(n)
        if self.flop_eqs is None:
            self.flop_eqs = pl.flop_keep_equities(self.hole3, flop, n, self.rng)
            self.flop_n = n
        elif n > self.flop_n:
            extra = n - self.flop_n
            more = pl.flop_keep_equities(self.hole3, flop, extra, self.rng)
            self.flop_eqs = [(a * self.flop_n + b * extra) / float(n)
                             for a, b in zip(self.flop_eqs, more)]
            self.flop_n = n
        return self.flop_eqs

    def equity(self, street, board):
        """My hand strength on this street (cached, so one street always means one bucket)."""
        if street in self.street_eq:
            return self.street_eq[street]
        if street == "flop" and len(self.hole) == 3:
            eqs = self.flop_equities(board[:3], FLOP_SAMPLES)
            best = max(range(3), key=lambda i: eqs[i])
            eq = eqs[best]
            keep = [c for i, c in enumerate(self.hole3) if i != best]
            self.street_draw[street] = pl.draw_flag(keep, board[:3])
        else:
            if street == "flop":
                self.street_draw[street] = pl.draw_flag(self.hole, board[:3])
            elif street == "turn":
                self.street_draw[street] = pl.draw_flag(self.hole, board[:4])
            if self.opp_range is None:
                self.opp_range, self.unseen = pl.build_opp_range(
                    self.hole3, board[:3], self.opp_discard)
            if street == "turn":
                cap = 150 if self.time_left < LOW_TIME_MS else 0
                eq = pl.turn_equity(self.hole, board[:4], self.opp_range, self.unseen,
                                    self.rng, max_pairs=cap, rivers_per_pair=TURN_RIVERS)
            else:
                eq = pl.river_strength(self.hole, board[:5], self.opp_range)
        self.street_eq[street] = eq
        return eq

    def street_state(self, req):
        """Abstract view of the betting: pot and stack at the start of the street, action
        letters this street, raises this street, last aggressor of the previous street
        (0 none / 1 me / 2 opponent), and how the opponent's latest bet compares with the
        abstract bet it was mapped to (ratio of the pot shares risked; None if no bet)."""
        street = req["street"]
        order = ("preflop", "flop", "turn", "river")
        prev = order[order.index(street) - 1]
        P = req["pot"] - req["my_bet"] - req["opp_bet"]
        S = req["my_stack"] + req["my_bet"]
        agg = 0
        hist = ""
        nraise = 0
        size_ratio = None
        bets = {"me": 0, "opp": 0}
        for h in req.get("history", ()):
            st = h.get("street")
            act = h.get("action")
            who = h.get("actor")
            if st == prev and act == "raise":
                agg = 1 if who == "me" else 2
            elif st == street:
                if act == "check":
                    hist += "x"
                elif act == "raise":
                    other = "opp" if who == "me" else "me"
                    amount = int(h.get("amount", 0))
                    letter = pl.classify_raise(amount, P, S, bets[who], bets[other])
                    if who == "opp" and amount > 0:
                        model = S if letter == "a" else pl.abs_amount(
                            letter, P, S, bets[who], bets[other])
                        base = P + bets[other]
                        size_ratio = ((amount / float(base + amount))
                                      / (model / float(base + model)))
                    hist += letter
                    bets[who] = amount
                    nraise += 1
        return P, S, hist, nraise, agg, size_ratio

    def postflop(self, req):
        legal = req["legal_actions"]
        street = req["street"]
        board = pl.cards_to_ids(req["board"])
        to_call = req["to_call"]
        pot = req["pot"]
        eq = self.equity(street, board)
        P, S, hist, nraise, agg, size_ratio = self.street_state(req)
        acts = pl.abs_actions(P, S, req["my_bet"], req["opp_bet"], nraise)
        letter = None
        rank = eq                     # share of hands weaker than mine on this street
        table = self.tables.get(street)
        if table is not None:
            bucket = pl.bucket_of(eq, table["edges"])
            rank = pl.bucket_percentile(bucket)       # overall strength rank, used by the rules
            if table.get("edges_draw") and street != "river":
                # Draw-aware tables: made hands and draws have their own strategy rows.
                bucket = pl.bucket2(eq, self.street_draw.get(street, False),
                                    table["edges_made"], table["edges_draw"])
            found = self.lookup(street, pl.pot_class(P), agg, hist, acts, bucket)
            if found is not None:
                letter = self.pick(found[0], found[1], legal, to_call)
        if street == "river" and RIVER_SOLVER:
            solved = None
            try:
                solved = self.river_solve(req, board, P, S)
            except Exception as e:
                self.errors += 1
                if self.errors <= 20:
                    log("river solver on hand %s: %r" % (req.get("hand_id"), e))
            if solved is not None:
                kind, amount = solved
                if kind == "b":
                    kind = "h" if amount <= 0.6 * pot else "p"
                final = self.adapt(kind, eq, rank, req)
                if final == kind and kind in ("h", "p", "r", "a") and "raise" in legal:
                    return self.raise_to(req, amount)
                return self.to_reply(final, req, P, S)
        if letter is None:
            letter = self.rule_action(eq, rank, req)
        elif to_call > 0 and size_ratio is not None:
            odds = to_call / float(pot + to_call)
            if letter == "f" and size_ratio < SMALL_BET_RATIO:
                # Anti-fold rule. The tables only know half-pot and bigger bets, so a
                # smaller bet would be folded to as if it were half the pot. Keep the
                # fold only in proportion to the bet's real size, and never fold a hand
                # that is getting the right price.
                if eq >= 1.6 * odds + 0.02 or self.rng.random() > size_ratio:
                    letter = "c"
            elif letter == "c" and size_ratio > BIG_BET_RATIO:
                # A bet much bigger than the one the table assumed: need a real hand.
                if eq < odds + 0.10:
                    letter = "f"
        letter = self.adapt(letter, eq, rank, req)
        if (street == "turn" and to_call > 0 and letter != "f"
                and req["my_stack"] - to_call <= TURN_SHOVE_LEFT
                and to_call / float(pot + to_call) >= TURN_SHOVE_MIN_ODDS
                and eq < TURN_SHOVE_CALL_EQ):
            letter = "f"
        return self.to_reply(letter, req, P, S)

    def river_solve(self, req, board, P, S):
        """Solve the river betting round for this hand and return (action, raise-to
        amount) for the current decision, or None to fall back on the tables."""
        table = self.tables.get("river")
        left = max(1, self.total_hands - self.hand_id + 1)
        if (table is None or not table.get("ranges") or self.my_discard is None
                or self.opp_discard is None or len(self.hole) != 2
                or self.time_left < RIVER_RESERVE_MS
                or self.time_left / float(left) < RIVER_MIN_MS_PER_HAND):
            return None
        me = 0 if self.seat == "big_blind" else 1
        if self.river_classes is None:
            agg = -1
            for h in req.get("history", ()):
                if h.get("street") == "turn" and h.get("action") == "raise":
                    agg = me if h.get("actor") == "me" else 1 - me
            start = table["ranges"].get("%d|%d" % (pl.pot_class(P), agg))
            if start is None:
                return None
            if self.opp_range is None:
                self.opp_range, self.unseen = pl.build_opp_range(
                    self.hole3, board[:3], self.opp_discard)
            ctx = pl._board_ctx(board[:5])
            turn, river = board[3], board[4]
            seen_by_them, _ = pl.build_opp_range([], board[:3], self.my_discard)
            # Holdings that do not fit a discard get a weight learned from this opponent's
            # showdowns (theirs) or a small fixed one (ours: we discard by simulation).
            low = self.opp.misfit_weight()
            raw_theirs = self.showdown_values(self.opp_range, ctx, (turn, river), low)
            raw_mine = self.showdown_values(seen_by_them, ctx, (turn, river, self.opp_discard),
                                            RIVER_OWN_MISFIT)
            theirs = self.range_values(raw_theirs, raw_mine, start[1 - me], table["edges"])
            mine = self.range_values(raw_mine, raw_theirs, start[me], table["edges"])
            if not mine or not theirs:
                return None
            mv, tv, class_of = riversolve.make_classes(mine, theirs, RIVER_CLASSES)
            my_class = class_of(pl._val2(ctx[0], ctx[1], ctx[2], self.hole[0], self.hole[1]))
            self.river_classes = (mv, tv, my_class)
        mv, tv, my_class = self.river_classes
        actual = []
        for h in req.get("history", ()):
            if h.get("street") == "river":
                if h.get("action") == "check":
                    actual.append(("x",))
                elif h.get("action") == "raise":
                    actual.append(("b", int(h.get("amount", 0))))
        root, node = riversolve.build_tree(P, S, actual)
        if node is None or node.player != me:
            return None
        r0, r1 = (mv, tv) if me == 0 else (tv, mv)
        riversolve.solve(root, r0, r1, RIVER_BUDGET_S)
        probs = riversolve.strategy(node, my_class)
        if probs is None:
            return None
        kept = [p if p >= RIVER_PURIFY else 0.0 for p in probs]
        total = sum(kept)
        if total <= 0:
            kept, total = probs, sum(probs)
        x = self.rng.random() * total
        pick = len(kept) - 1
        for i, p in enumerate(kept):
            x -= p
            if x <= 0 and p > 0:
                pick = i
                break
        return node.acts[pick], node.amounts[pick]

    @staticmethod
    def showdown_values(pairs, ctx, dead, low):
        """(showdown value, weight) for every holding in a range; `low` is the weight of
        holdings that do not fit the discard."""
        kb, fs, mb = ctx
        return [(pl._val2(kb, fs, mb, a, b), w if w >= 1.0 else low) for a, b, w in pairs
                if a not in dead and b not in dead]

    @staticmethod
    def range_values(vals, against, start, edges):
        """Reweight a range by how much of each strength bucket the trained strategy
        still holds when the river starts. A holding's bucket is found as in training:
        its chance of beating the other player's discard-weighted range."""
        if not vals or not against:
            return []
        ref = sorted(against)
        ref_vals = [v for v, _ in ref]
        cum = [0.0]
        for _, w in ref:
            cum.append(cum[-1] + w)
        total_ref = cum[-1] or 1.0
        total = float(sum(start)) or 1.0
        quant = (0.0,) + pl.BUCKET_QUANTILES + (1.0,)
        scale = [(start[b] / total) / (quant[b + 1] - quant[b]) for b in range(len(start))]
        out = []
        for v, w in vals:
            lo = bisect_left(ref_vals, v)
            hi = bisect_right(ref_vals, v)
            strength = (cum[lo] + 0.5 * (cum[hi] - cum[lo])) / total_ref
            out.append((v, w * scale[pl.bucket_of(strength, edges)]))
        return out

    def adapt(self, letter, eq, rank, req):
        """Shift the chosen action towards what beats this opponent (see opponent.py).
        Every factor is 0 until the opponent has clearly left balanced play."""
        opp = self.opp
        to_call = req["to_call"]
        can_raise = "raise" in req["legal_actions"]
        station = opp.station()
        if to_call > 0:
            odds = to_call / float(req["pot"] + to_call)
            if letter in ("r", "a") and rank < 0.45 and self.rng.random() < station:
                letter = "f"                     # no bluff raises against someone who calls
            if letter == "f":
                loose = opp.call_lighter()
                # At full strength this is a plain pot-odds call against any two cards.
                if loose > 0.1 and eq >= odds + 0.05 + 0.25 * (1.0 - loose):
                    letter = "c"
            elif letter == "c" and FLOP_BARREL_AWARE and req.get("street") == "flop" \
                    and opp.barreler() > 0.1 and rank < 0.30 + 0.20 * opp.barreler():
                letter = "f"                     # this call would mostly face another bet
            elif (letter == "c" and RIVER_VALUE_FOLD and req.get("street") == "river"
                    and odds >= 0.2 and opp.river_value() > 0.1
                    and rank < 0.30 + 0.40 * opp.river_value()):
                letter = "f"                     # their river bets are value: drop bluff-catchers
            elif letter == "c":
                tight = opp.fold_more()
                if tight > 0.1 and rank < tight * min(0.80, 2.4 * odds):
                    letter = "f"                 # their bets are strong: drop the bluff-catchers
            return letter
        if letter in ("h", "p", "a"):
            if rank < 0.40 and self.rng.random() < station:
                return "x"                       # no bluffs against someone who calls
            size, strength = opp.best_bluff()
            if rank < 0.40 and strength * EXPLOIT_STRENGTH > 0.3 and letter != "a":
                return size                      # a bluff anyway: use their weakest size
            if (EXPLOIT_STRENGTH >= 0.5 and rank >= 0.70 and letter in ("p", "a")
                    and opp.value_small()):
                return "h"                       # strong hand: do not bet them out of the pot
        elif letter == "x" and can_raise:
            if rank >= 0.62 and self.rng.random() < station:
                return "p" if rank >= 0.85 else "h"      # thinner value bets instead
            size, strength = opp.best_bluff()
            strength *= EXPLOIT_STRENGTH
            if strength > 0.05 and rank < OVERFOLD_BLUFF_RANK and self.rng.random() < strength:
                return size                      # they fold too much: bet the weaker half,
                                                 # in the size they fold to most profitably
        return letter

    @staticmethod
    def must_defend(rank, req):
        """Minimum-defence rule: against a bet that risks the share `alpha` of the final
        pot, folding more than that share of hands lets any two cards bet at a profit.
        So only the weakest hands may fold."""
        alpha = req["opp_bet"] / float(req["pot"]) if req["pot"] > 0 else 1.0
        return rank >= DEFEND_FACTOR * alpha

    def pick(self, acts, probs, legal, to_call):
        """Sample an abstract action from a table row, keeping only what is legal now."""
        weights = {}
        for a, w in zip(acts, probs):
            if w < PURIFY_BELOW:
                continue
            if a in "hpra" and "raise" not in legal:
                a = "c" if to_call > 0 else "x"
            if a == "x" and to_call > 0:
                a = "c"
            if a in "fc" and to_call <= 0:
                a = "x"
            weights[a] = weights.get(a, 0) + w
        total = sum(weights.values())
        if total <= 0:
            return None
        x = self.rng.random() * total
        for a, w in weights.items():
            x -= w
            if x <= 0:
                return a
        return a

    def rule_action(self, eq, rank, req):
        """Rules for spots the tables do not cover: bet the best hands, and when
        facing a bet fold only what the minimum-defence rule allows."""
        legal = req["legal_actions"]
        to_call = req["to_call"]
        can_raise = "raise" in legal
        if to_call <= 0:
            if can_raise and rank >= 0.90:
                return "p"
            if can_raise and rank >= 0.70:
                return "h"
            if can_raise and rank < 0.10 and self.rng.random() < 0.30:
                return "h"                       # an occasional bluff with the worst hands
            return "x"
        odds = to_call / float(req["pot"] + to_call)
        if can_raise and rank >= 0.95:
            return "r"
        if eq >= 1.6 * odds + 0.02 or self.must_defend(rank, req):
            return "c"
        return "f"

    def to_reply(self, letter, req, P, S):
        legal = req["legal_actions"]
        to_call = req["to_call"]
        if letter in ("h", "p", "r", "a") and "raise" in legal:
            if letter == "a":
                amount = req["max_raise"]
            else:
                amount = pl.abs_amount(letter, P, S, req["my_bet"], req["opp_bet"])
            return self.raise_to(req, amount)
        if letter == "f" and to_call > 0:
            return {"type": "action", "action": "fold"}
        if to_call > 0:
            return {"type": "action", "action": "call"}
        return {"type": "action", "action": "check"}

    def raise_to(self, req, amount):
        if "raise" not in req["legal_actions"]:
            return self.passive(req)
        lo, hi = req["min_raise"], req["max_raise"]
        amount = int(max(lo, min(hi, amount)))
        if amount >= 0.8 * hi:
            amount = hi                      # do not leave a few chips behind
        return {"type": "action", "action": "raise", "amount": amount}

    @staticmethod
    def passive(req):
        if "check" in req["legal_actions"]:
            return {"type": "action", "action": "check"}
        return {"type": "action", "action": "call"}

    # ---------------------------------------------------------------- entry

    def act(self, req):
        legal = req.get("legal_actions", ())
        self.time_left = int(req.get("time_left_ms", self.time_left))
        try:
            if self.locked:
                return {"type": "action", "action": "check" if "check" in legal else "fold"}
            if self.time_left < PANIC_TIME_MS:
                return self.safe_action(req)
            if req.get("street") == "preflop":
                if self.pre is None:
                    return self.safe_action(req)
                return self.preflop(req)
            return self.postflop(req)
        except Exception as e:
            self.errors += 1
            if self.errors <= 20:
                log("act error on hand %s: %r" % (req.get("hand_id"), e))
            return self.safe_action(req)

    @staticmethod
    def safe_action(req):
        """Used after an error or when the clock is almost gone: check, or call a cheap bet."""
        legal = req.get("legal_actions", ())
        if "check" in legal:
            return {"type": "action", "action": "check"}
        to_call = req.get("to_call", 0)
        pot = req.get("pot", 0)
        if "call" in legal and to_call * 4 <= pot:
            return {"type": "action", "action": "call"}
        return {"type": "action", "action": "fold"}

    def discard(self, req):
        cards = req.get("hole_cards", [])
        self.time_left = int(req.get("time_left_ms", self.time_left))
        try:
            self.hole3 = pl.cards_to_ids(cards)
            flop = pl.cards_to_ids(req["board"])[:3]
            if self.time_left < PANIC_TIME_MS:
                raise RuntimeError("low on time")
            eqs = self.flop_equities(flop, DISCARD_SAMPLES)
            drop = max(range(3), key=lambda i: eqs[i])
            return {"type": "discard", "card": cards[drop]}
        except Exception as e:
            self.errors += 1
            if self.errors <= 20:
                log("discard error on hand %s: %r" % (req.get("hand_id"), e))
            # Same choice the engine makes for an illegal discard: the lowest card.
            try:
                if not cards:
                    cards = [pl.CARD_STR[c] for c in self.hole3]
                worst = min(cards, key=lambda c: (pl.RANKS.index(c[0]), pl.SUITS.index(c[1])))
            except Exception:
                worst = cards[0] if cards else "2s"
            return {"type": "discard", "card": worst}


def main():
    bot = Bot()
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if not isinstance(msg, dict):
            continue
        t = msg.get("type")
        reply = None
        if t == "action_request":
            try:
                reply = bot.act(msg)
            except Exception as e:           # last resort: never die on a request
                log("act failed: %r" % (e,))
                legal = msg.get("legal_actions") or ()
                reply = {"type": "action", "action": "check" if "check" in legal else "fold"}
        elif t == "discard_request":
            try:
                reply = bot.discard(msg)
            except Exception as e:
                log("discard failed: %r" % (e,))
                reply = {"type": "discard", "card": (msg.get("hole_cards") or ["2s"])[0]}
        elif t == "match_end":
            log(bot.opp.summary())
            break
        else:
            try:
                if t == "new_hand":
                    bot.on_new_hand(msg)
                elif t == "hand_result":
                    bot.on_hand_result(msg)
                elif t == "discard_result":
                    bot.on_discard_result(msg)
                elif t == "init":
                    bot.on_init(msg)
            except Exception as e:
                log("state error on %s: %r" % (t, e))
            continue
        out.write(json.dumps(reply, separators=(",", ":")) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
