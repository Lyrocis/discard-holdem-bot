"""
Checks the eval5 / eval6 / eval7 evaluators against the organisers' evaluator
in Starter_Kit/engine.py, and times them.

    python3 tests/test_eval.py
"""

import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "mccfr_bot"))
sys.path.insert(0, os.path.join(ROOT, "Starter_Kit"))

import pokerlib as pl          # noqa: E402

if not os.path.isfile(os.path.join(ROOT, "Starter_Kit", "engine.py")):
    print("skipped: put the organisers' starter kit in Starter_Kit/ (engine.py) to run this check")
    sys.exit(0)
import engine                  # noqa: E402


def ref_value(cards):
    """Reference: best five of the given card strings, via engine.rank5."""
    from itertools import combinations
    return max(engine.rank5(c) for c in combinations(cards, 5))


def main():
    rng = random.Random(12345)
    deck = list(pl.CARD_STR)

    # 1. Categories and ordering agree with the reference on random hands.
    for n, fn in ((5, pl.eval5), (6, pl.eval6), (7, pl.eval7)):
        seen_cats = set()
        prev = None
        for _ in range(30000):
            cards = rng.sample(deck, n)
            ids = pl.cards_to_ids(cards)
            mine = fn(ids)
            ref = ref_value(cards)
            assert pl.category(mine) == ref[0], (cards, mine, ref)
            assert pl.evaluate(ids) == mine
            seen_cats.add(ref[0])
            if prev is not None:
                pm, pr = prev
                assert (mine > pm) == (ref > pr) and (mine == pm) == (ref == pr), (cards, mine, ref, pm, pr)
            prev = (mine, ref)
        print("eval%d: 30000 random hands agree with engine.py (categories seen: %s)"
              % (n, sorted(seen_cats)))

    # 2. Rare categories and edge cases, by construction.
    cases = [
        (["As", "Ks", "Qs", "Js", "Ts", "2d", "3c"], 8),
        (["5h", "4h", "3h", "2h", "Ah", "Kd", "Kc"], 8),     # steel wheel
        (["9s", "9h", "9d", "9c", "Ks", "Kh", "Kd"], 7),
        (["7s", "7h", "7d", "Kc", "Ks", "2h", "2d"], 6),
        (["7s", "7h", "7d", "Kc", "Ks", "Kh", "2d"], 6),     # two trips
        (["Ad", "Jd", "8d", "6d", "2d", "As", "Ah"], 5),
        (["As", "2d", "3h", "4c", "5s", "Kd", "Kc"], 4),     # wheel
        (["Qs", "Kd", "Ah", "2c", "3s", "7d", "9c"], 0),     # no wrap-around straight
        (["Ts", "Jh", "Qd", "Kc", "As", "9c", "9d"], 4),
    ]
    for cards, cat in cases:
        v = pl.eval7(pl.cards_to_ids(cards))
        assert pl.category(v) == cat == ref_value(cards)[0], (cards, v)
    wheel = pl.eval5(pl.cards_to_ids(["As", "2d", "3h", "4c", "5s"]))
    six_high = pl.eval5(pl.cards_to_ids(["2d", "3h", "4c", "5s", "6s"]))
    assert wheel < six_high
    print("edge cases agree (straight flush, wheel, two trips, no wrap-around)")

    # 3. Head-to-head results agree on full deals.
    for _ in range(20000):
        d = rng.sample(deck, 9)
        a, b, board = d[0:2], d[2:4], d[4:9]
        ref = (engine.best_hand(a, board) > engine.best_hand(b, board)) - \
              (engine.best_hand(a, board) < engine.best_hand(b, board))
        mine = pl.showdown_sign(pl.cards_to_ids(a), pl.cards_to_ids(b), pl.cards_to_ids(board))
        assert ref == mine, (a, b, board)
    print("showdown results agree on 20000 deals")

    # 4. Speed.
    hands = [rng.sample(range(52), 7) for _ in range(200000)]
    t0 = time.perf_counter()
    for h in hands:
        pl.eval7(h)
    dt = time.perf_counter() - t0
    print("eval7: %.2f microseconds per hand" % (dt / len(hands) * 1e6))
    print("table sizes: NF %d entries" % len(pl.NF))
    print("ALL OK")


if __name__ == "__main__":
    main()
