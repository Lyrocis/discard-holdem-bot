"""
opponent.py - what the bot learns about its opponent during one leg.

Every finished hand updates a few frequencies. Each starts from a neutral
prior that counts as a handful of imaginary observations, so the bot plays its
normal strategy until real evidence builds up, and every adjustment derived
from them is a number between 0 (no change) and 1 (full change).

The thresholds are set from measurements: against the bot's own table strategy
the frequencies come out at about 0.25-0.30 bets per decision, 0.42-0.52 folds
per bet faced and 0.71-0.73 shown strength, and all adjustments stay at 0.

Nothing is kept between legs: a new bot process starts with the priors again.
"""

import pokerlib as pl

SHOVE_SIZE = pl.ALLIN_FRAC * pl.STACK
OVERFOLD_START = {"flop": 0.48, "turn": 0.52, "river": 0.58}
RIVER_SHOWN_BASE = 0.73    # strength of river bets shown down by the bot's own table strategy
BARREL_BASE = 0.35         # set from measurements against the bot's own table strategy


def clamp01(x):
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


class Stat(object):
    """A frequency with a prior: (hits + prior * weight) / (trials + weight)."""

    __slots__ = ("prior", "weight", "num", "den", "decay")

    def __init__(self, prior, weight, decay=1.0):
        self.prior = prior
        self.weight = float(weight)
        self.num = 0.0
        self.den = 0.0
        self.decay = decay            # below 1, older observations fade: recent play counts more

    def add(self, hit, trials=1.0):
        if self.decay < 1.0:
            self.num *= self.decay
            self.den *= self.decay
        self.num += hit
        self.den += trials

    def value(self):
        return (self.num + self.prior * self.weight) / (self.den + self.weight)


class OpponentModel(object):
    def __init__(self):
        self.bet = Stat(0.28, 20)            # after the flop: bets or raises per decision
        self.fold = Stat(0.42, 12)           # after the flop: folds per bet or raise faced
        # Folds to our opening bets by size: up to 0.6 of the pot, and bigger.
        # These fade (about the last 30 bets count), so an opponent who starts calling
        # after being bluffed is noticed quickly.
        self.fold_size = {"small": Stat(0.44, 10, 0.97), "big": Stat(0.55, 10, 0.97)}
        # After betting the flop and being called, how often they bet the turn again.
        self.barrel = Stat(BARREL_BASE, 10)
        # Strength (share of all two-card hands beaten) of hands shown down after they bet
        # or raised the river. Fades, so it follows an opponent who starts bluffing more.
        self.river_shown = Stat(RIVER_SHOWN_BASE, 5, 0.95)
        # The same per street. Priors are what the bot's own table strategy does.
        self.fold_street = {"flop": Stat(0.38, 10), "turn": Stat(0.43, 10),
                            "river": Stat(0.50, 10)}
        self.shown = Stat(0.72, 6)           # strength of the hands shown down after betting
        self.shove = Stat(0.05, 8)           # preflop all-ins per hand in which they acted
        self.threebet = Stat(0.15, 10)       # re-raises per preflop raise of ours
        self.open = Stat(0.70, 10)           # raises when first to act on the button
        self.fold_to_open = Stat(0.20, 10)   # folds to our button raise
        self.discard_fit = Stat(0.75, 8)     # shown hands that fit their own discard
        self.hands = 0

    # ------------------------------------------------------------ learning

    def observe(self, msg, my_seat):
        """Update from a hand_result message."""
        self.hands += 1
        on_button = my_seat == "button"
        bets = {"me": 1 if on_button else 2, "opp": 2 if on_button else 1}
        street = "preflop"
        pf_raises = 0
        last_raiser = None
        opp_acted_pf = False
        opp_shoved = False
        opp_bet_after_flop = False
        opp_bet_river = False
        flop_bettor = None           # who bet or raised last on the flop
        barrel_pending = False       # they bet the flop, we called: watch their turn action
        pot = 3                      # chips in the pot when the current street started
        my_open = None               # size class of my opening bet on this street
        for h in msg.get("history") or ():
            st, who, act = h.get("street"), h.get("actor"), h.get("action")
            amount = h.get("amount")
            if who not in bets:
                continue
            if st != street:
                pot = pot - 3 + bets["me"] + bets["opp"] if street == "preflop" \
                    else pot + bets["me"] + bets["opp"]
                barrel_pending = street == "flop" and st == "turn" and flop_bettor == "opp"
                street = st
                bets = {"me": 0, "opp": 0}
                my_open = None
            other = "me" if who == "opp" else "opp"
            facing = bets[other] > bets[who]
            if who == "opp":
                if st == "preflop":
                    if act == "raise" and amount is not None and amount >= SHOVE_SIZE:
                        opp_shoved = True
                    if not opp_acted_pf and not on_button and pf_raises == 0:
                        self.open.add(1.0 if act == "raise" else 0.0)
                    if last_raiser == "me":
                        self.threebet.add(1.0 if act == "raise" else 0.0)
                        if pf_raises == 1 and on_button:
                            self.fold_to_open.add(1.0 if act == "fold" else 0.0)
                    opp_acted_pf = True
                else:
                    if barrel_pending and st == "turn":
                        if not facing:
                            self.barrel.add(1.0 if act == "raise" else 0.0)
                        barrel_pending = False
                    self.bet.add(1.0 if act == "raise" else 0.0)
                    if act == "raise":
                        opp_bet_after_flop = True
                        if st == "river":
                            opp_bet_river = True
                    if facing and my_open is not None and bets["opp"] == 0:
                        self.fold_size[my_open].add(1.0 if act == "fold" else 0.0)
                    if facing:
                        self.fold.add(1.0 if act == "fold" else 0.0)
                        if st in self.fold_street:
                            self.fold_street[st].add(1.0 if act == "fold" else 0.0)
            if (act == "raise" and amount is not None and who == "me" and st != "preflop"
                    and bets["me"] == 0 and bets["opp"] == 0 and pot > 0):
                my_open = "small" if amount <= 0.6 * pot else "big"
            if act == "raise" and st == "flop":
                flop_bettor = who
            if act == "raise" and amount is not None:
                if st == "preflop":
                    pf_raises += 1
                    last_raiser = who
                bets[who] = amount
            elif act == "call":
                bets[who] = bets[other]
        if opp_acted_pf:
            self.shove.add(1.0 if opp_shoved else 0.0)
        cards = msg.get("opp_hole_cards")
        board = msg.get("board") or ()
        discard = msg.get("opp_discard")
        if cards and len(cards) == 2 and discard and len(board) >= 3:
            kept = sorted(pl.cards_to_ids(cards))
            fits, _ = pl.build_opp_range([], pl.cards_to_ids(board[:3]), pl.CARD_ID[discard])
            for a, b, w in fits:
                if a == kept[0] and b == kept[1]:
                    self.discard_fit.add(1.0 if w >= 1.0 else 0.0)
                    break
        if (opp_bet_after_flop and msg.get("result") == "showdown"
                and cards and len(cards) == 2 and len(board) == 5):
            strength = pl.hand_percentile(pl.cards_to_ids(cards), pl.cards_to_ids(board))
            self.shown.add(strength)
            if opp_bet_river:
                self.river_shown.add(strength)

    # --------------------------------------------------------- adjustments

    def call_lighter(self):
        """0..1: they bet far more often than a balanced player, or the hands they
        show down after betting are weak. Either way their bets deserve less respect."""
        often = clamp01((self.bet.value() - 0.50) / 0.30)
        weak = clamp01((0.63 - self.shown.value()) / 0.16)
        return max(often, weak)

    def fold_more(self):
        """0..1: they bet rarely and show down strong hands when they do."""
        return (clamp01((self.shown.value() - 0.75) / 0.08)
                * clamp01((0.24 - self.bet.value()) / 0.06))

    def station(self):
        """0..1: they hardly ever fold to a bet, so bluffs lose and thin value bets win."""
        return clamp01((0.28 - self.fold.value()) / 0.18)

    def over_folder(self, street=None):
        """0..1: they fold to bets on this street much more than a balanced player.
        The ramp starts about ten points above the balanced rate for the street."""
        stat = self.fold_street.get(street)
        if stat is None:
            return clamp01((self.fold.value() - 0.54) / 0.14)
        start = OVERFOLD_START[street]
        return clamp01((stat.value() - start) / 0.12)

    def best_bluff(self):
        """(bet letter, strength 0..1) of the most profitable bluff size against this
        opponent. A bluff of s pots that is folded to a share f of the time earns
        f - (1 - f) * s pots. Against the bot's own strategy that is 0.10 to 0.16;
        the strength starts rising at 0.28 and is full at 0.45."""
        fs = self.fold_size["small"].value()
        fb = self.fold_size["big"].value()
        ev_small = fs - (1.0 - fs) * 0.5
        ev_big = fb - (1.0 - fb) * 1.0
        if ev_big > ev_small:
            return "p", clamp01((ev_big - 0.28) / 0.17)
        return "h", clamp01((ev_small - 0.28) / 0.17)

    def barreler(self):
        """0..1: after a called flop bet they bet the turn far more often than a
        balanced player, so a weak flop call usually just faces another bet."""
        return clamp01((self.barrel.value() - BARREL_BASE - 0.10) / 0.15)

    def river_value(self):
        """0..1: their river bets are much stronger than a balanced player's, so our
        marginal river calls mostly pay off value bets. Measured: balanced 0.73,
        sparring bot A 0.83, sparring bot B 0.85, an older build 0.70."""
        return clamp01((self.river_shown.value() - 0.76) / 0.08)

    def value_small(self):
        """True when they fold to big bets much more than to small ones, so a strong
        hand earns more by betting small."""
        fs = self.fold_size["small"].value()
        fb = self.fold_size["big"].value()
        return fb > 0.68 and fb - fs > 0.12

    def misfit_weight(self):
        """Weight for holdings that do not fit the opponent's discard, relative to 1 for
        those that do. About 15% of holdings fit a typical discard, so if a share c of
        their shown hands fit, the rest deserve (1 - c) / c * 0.18."""
        c = self.discard_fit.value()
        return min(1.0, max(0.0, (1.0 - c) / max(c, 0.05) * 0.18))

    def shove_range(self, default):
        """Share of hands behind a preflop all-in: never tighter than the default."""
        return max(default, min(1.0, 1.25 * self.shove.value()))

    def summary(self):
        return ("opponent after %d hands: bets %.2f, folds to bets %.2f (flop %.2f, turn %.2f, "
                "river %.2f; small bets %.2f, big bets %.2f), barrels turn %.2f, river bets shown %.2f, shown strength %.2f "
                "(%d shown), shoves %.2f, re-raises %.2f, opens %.2f, folds to open %.2f, "
                "discard fit %.2f | "
                "call lighter %.2f, fold more %.2f, station %.2f, over-folder %.2f"
                % (self.hands, self.bet.value(), self.fold.value(),
                   self.fold_street["flop"].value(), self.fold_street["turn"].value(),
                   self.fold_street["river"].value(), self.fold_size["small"].value(),
                   self.fold_size["big"].value(), self.barrel.value(),
                   self.river_shown.value(), self.shown.value(),
                   int(self.shown.den), self.shove.value(), self.threebet.value(),
                   self.open.value(), self.fold_to_open.value(), self.discard_fit.value(),
                   self.call_lighter(),
                   self.fold_more(), self.station(), self.over_folder()))
