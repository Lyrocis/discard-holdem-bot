"""
Builds mccfr_bot/tables/preflop.json: everything the bot needs before the flop.

  e2         heads-up equity of each of the 169 two-card starting hands
  weights    how the three two-card combinations of a three-card hand (ranked
             best, middle, worst) combine into one strength number; fitted to
             simulated Discard Hold'em all-in equity
  quantiles  strength quantiles over all 22,100 three-card hands, so the bot
             can turn a strength into "better than x% of hands"
  matrix     equity of a hand in percentile bin i against a hand in bin j,
             used for equity against a range (top 20% of hands, and so on)

    python3 training/train_preflop.py [--workers 8] [--quick]
"""

import argparse
import itertools
import json
import multiprocessing as mp
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "mccfr_bot"))

import pokerlib as pl      # noqa: E402

OUT = os.path.join(ROOT, "mccfr_bot", "tables", "preflop.json")
BINS = 20


def class_cards(idx):
    """A representative pair of cards for two-card class idx (see pokerlib.combo_class)."""
    for a in range(52):
        for b in range(a + 1, 52):
            if pl.combo_class(a, b) == idx:
                return a, b
    raise ValueError(idx)


def e2_job(args):
    classes, n, seed = args
    rng = random.Random(seed)
    out = {}
    for idx in classes:
        a, b = class_cards(idx)
        deck = [c for c in range(52) if c != a and c != b]
        win = 0.0
        for _ in range(n):
            d = rng.sample(deck, 7)
            s = pl.showdown_sign((a, b), (d[0], d[1]), d[2:7])
            win += 0.5 * (s + 1)
        out[idx] = win / n
    return out


def best_keep_value(h, ctx):
    kb, fs, mb = ctx
    a = pl._val2(kb, fs, mb, h[0], h[1])
    b = pl._val2(kb, fs, mb, h[0], h[2])
    c = pl._val2(kb, fs, mb, h[1], h[2])
    return max(a, b, c)


def sim3_job(args):
    """All-in equity of three-card hands when both players keep their best two cards."""
    hands, n, seed = args
    rng = random.Random(seed)
    out = []
    for h in hands:
        dead = set(h)
        deck = [c for c in range(52) if c not in dead]
        win = 0.0
        for _ in range(n):
            d = rng.sample(deck, 8)
            ctx = pl._board_ctx(d[3:8])
            mv = best_keep_value(h, ctx)
            ov = best_keep_value(d[0:3], ctx)
            win += 1.0 if mv > ov else (0.5 if mv == ov else 0.0)
        out.append(win / n)
    return out


def matrix_job(args):
    n, seed, e2, weights, quantiles = args
    rng = random.Random(seed)
    wins = [[0.0] * BINS for _ in range(BINS)]
    cnt = [[0] * BINS for _ in range(BINS)]
    deck = list(range(52))
    top = BINS - 1
    for _ in range(n):
        d = rng.sample(deck, 11)
        ha, hb = d[0:3], d[3:6]
        ia = min(top, int(pl.percentile(pl.preflop_strength(ha, e2, weights), quantiles) * BINS))
        ib = min(top, int(pl.percentile(pl.preflop_strength(hb, e2, weights), quantiles) * BINS))
        ctx = pl._board_ctx(d[6:11])
        va = best_keep_value(ha, ctx)
        vb = best_keep_value(hb, ctx)
        wins[ia][ib] += 1.0 if va > vb else (0.5 if va == vb else 0.0)
        cnt[ia][ib] += 1
    return wins, cnt


def solve(a, b):
    """Solve the linear system a x = b by Gaussian elimination."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[piv] = m[piv], m[col]
        for r in range(n):
            if r != col:
                f = m[r][col] / m[col][col]
                for c in range(col, n + 1):
                    m[r][c] -= f * m[col][c]
    return [m[i][n] / m[i][i] for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--quick", action="store_true", help="small sample sizes, for a smoke test")
    args = ap.parse_args()
    w = args.workers
    scale = 0.1 if args.quick else 1.0
    t0 = time.time()
    pool = mp.get_context("spawn").Pool(w)

    # 1. Two-card equities.
    n2 = int(40000 * scale)
    chunks = [list(range(169))[i::w] for i in range(w)]
    e2 = [0.0] * 169
    for part in pool.map(e2_job, [(c, n2, 1000 + i) for i, c in enumerate(chunks)]):
        for idx, v in part.items():
            e2[idx] = v
    print("two-card equities done (%.0fs): AA %.3f, 72o %.3f"
          % (time.time() - t0, e2[12], e2[pl.combo_class(pl.CARD_ID['7s'], pl.CARD_ID['2h'])]))

    # 2. Fit the combination weights to simulated three-card equity.
    rng = random.Random(7)
    hands = [rng.sample(range(52), 3) for _ in range(int(6000 * scale))]
    n3 = int(4000 * scale)
    parts = [hands[i::w] for i in range(w)]
    sims = pool.map(sim3_job, [(p, n3, 2000 + i) for i, p in enumerate(parts)])
    xs, ys = [], []
    for p, s in zip(parts, sims):
        for h, y in zip(p, s):
            xs.append([1.0] + pl.combo_strengths(h, e2))
            ys.append(y)
    ata = [[sum(x[i] * x[j] for x in xs) for j in range(4)] for i in range(4)]
    aty = [sum(x[i] * y for x, y in zip(xs, ys)) for i in range(4)]
    weights = solve(ata, aty)
    mean_y = sum(ys) / len(ys)
    ss_tot = sum((y - mean_y) ** 2 for y in ys)
    ss_res = sum((y - sum(wt * xi for wt, xi in zip(weights, x))) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ss_res / ss_tot
    print("weights (intercept, best, middle, worst): %s   R^2 = %.4f   (%.0fs)"
          % ([round(v, 4) for v in weights], r2, time.time() - t0))

    # 3. Strength quantiles over every three-card hand.
    strengths = sorted(pl.preflop_strength(h, e2, weights)
                       for h in itertools.combinations(range(52), 3))
    n = len(strengths)
    quantiles = [strengths[min(n - 1, (i + 1) * n // 200)] for i in range(199)]

    # 4. Bin-versus-bin equity matrix.
    nm = int(1500000 * scale)
    res = pool.map(matrix_job, [(nm, 3000 + i, e2, weights, quantiles) for i in range(w)])
    wins = [[sum(r[0][i][j] for r in res) for j in range(BINS)] for i in range(BINS)]
    cnt = [[sum(r[1][i][j] for r in res) for j in range(BINS)] for i in range(BINS)]
    matrix = [[0.5] * BINS for _ in range(BINS)]
    for i in range(BINS):
        for j in range(BINS):
            games = cnt[i][j] + cnt[j][i]
            if games:
                matrix[i][j] = (wins[i][j] + cnt[j][i] - wins[j][i]) / games
    pool.close()
    pool.join()

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    data = {
        "about": "Preflop tables for the Discard Hold'em bot (see training/train_preflop.py)",
        "e2": [round(v, 4) for v in e2],
        "weights": [round(v, 5) for v in weights],
        "fit_r2": round(r2, 4),
        "quantiles": [round(v, 5) for v in quantiles],
        "bins": BINS,
        "matrix": [[round(v, 3) for v in row] for row in matrix],
    }
    with open(OUT, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    print("bottom bin vs top bin %.3f, top vs bottom %.3f, middle vs middle %.3f"
          % (matrix[0][BINS - 1], matrix[BINS - 1][0], matrix[BINS // 2][BINS // 2]))
    print("wrote %s (%d bytes) in %.0fs" % (OUT, os.path.getsize(OUT), time.time() - t0))


if __name__ == "__main__":
    main()
