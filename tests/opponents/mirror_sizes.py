"""
Mirror opponents: the shipped bot's own strategy with different opening-bet sizes after
the flop. Everything else (preflop, calls, raises, discards) is unchanged, so any chips a
mirror wins against the shipped bot come from the bet sizes alone.

    small   every opening bet is a quarter of the pot
    over    every opening bet is 1.6 times the pot
    mixed   each opening bet is a random size: 0.2, 0.33, 0.75 or 1.5 times the pot
    plain   no change (control: should come out level)
"""

import os
import sys

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "mccfr_bot"))

import bot as base      # noqa: E402

SIZES = {"small": (0.25,), "over": (1.6,), "mixed": (0.2, 0.33, 0.75, 1.5)}


def run(mode):
    class Mirror(base.Bot):
        def to_reply(self, letter, req, P, S):
            if (mode in SIZES and letter in ("h", "p") and req["to_call"] <= 0
                    and "raise" in req["legal_actions"]):
                frac = self.rng.choice(SIZES[mode])
                return self.raise_to(req, req["opp_bet"] + max(2, int(round(frac * req["pot"]))))
            return super().to_reply(letter, req, P, S)

    base.Bot = Mirror
    base.main()
