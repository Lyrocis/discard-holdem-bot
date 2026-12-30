"""
External-sampling MCCFR for the postflop streets of Discard Hold'em.

The game after the flop is a Markov chain over betting states: each node is
(street, pot, bets so far) and the next node depends only on the current one
and the action taken. Each iteration samples one deal (the chance moves) and
walks that chain; for the player being trained every action is tried and its
regret updated, while the other player's action is sampled from the current
strategy. The time-averaged strategy converges towards a Nash equilibrium of
the abstracted game.

Training runs in rounds. Within a round the strategy is frozen and every
worker collects regret on its own sample of deals; the collected regret is
then added up, which makes one round one proper (minibatch) CFR iteration.
Rounds are weighted linearly, so the noisy early ones fade out.

Stages (each can be run on its own):

    python3 training/train_mccfr.py pool    # sample deals and compute hand strengths
    python3 training/train_mccfr.py train   # run MCCFR on the pool, write a checkpoint
    python3 training/train_mccfr.py export  # write mccfr_bot/tables/{flop,turn,river}.json
    python3 training/train_mccfr.py all     # the three stages in order

Abstraction
  cards    16 strength buckets per street. Flop: equity of the best two-card
           keep. Turn and river: equity against the opponent's kept cards,
           weighted by how well they fit the exposed discard.
  bets     check, half pot, pot, all-in; fold, call, pot-sized raise, all-in;
           at most four bets or raises per street, as in the real game.
  history  a node is identified by the pot class at the start of the street,
           who made the last bet on the previous street, and the action
           sequence on the current street.
"""

import argparse
import json
import multiprocessing as mp
import os
import pickle
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Which bot folder to train for and where to keep the work files. The defaults are the
# shipped bot and work_precise, whose pool has the draw flags and accurate equities its
# tables were trained on.
# An experiment uses e.g. BOT_DIR=mccfr_bot_v3 WORK_DIR=work_experiment.
BOT_DIR = os.environ.get("BOT_DIR", "mccfr_bot")
sys.path.insert(0, os.path.join(ROOT, BOT_DIR))

import pokerlib as pl      # noqa: E402

TABLES = os.path.join(ROOT, BOT_DIR, "tables")
WORK = os.path.join(ROOT, "training", os.environ.get("WORK_DIR", "work_precise"))
DRAW = hasattr(pl, "draw_flag")     # draw-aware buckets on the flop and turn
POOL_FILE = os.path.join(WORK, "pool.pkl")
CKPT_FILE = os.path.join(WORK, "checkpoint.pkl")

NB = pl.NUM_BUCKETS
BUCKET_QUANTILES = pl.BUCKET_QUANTILES
# Samples per flop equity estimate and simulated rivers per opponent holding on the turn.
# The bot must use the same values (FLOP_SAMPLES, TURN_RIVERS in bot.py) so that a strength
# bucket means the same thing in training and in play.
N_FLOP_SAMPLES = int(os.environ.get("FLOP_SAMPLES", "5000"))
TURN_RIVERS = int(os.environ.get("TURN_RIVERS", "4"))
STREET_NAMES = ("flop", "turn", "river")

# Flop situations the postflop game starts from: pot, who raised last preflop
# (-1 nobody, 0 big blind, 1 button), the button's and the big blind's range
# as percentile intervals of preflop strength, and a sampling weight. The
# ranges follow the bot's own preflop strategy.
SCENARIOS = (
    (4,   -1, (0.08, 0.30), (0.00, 0.70), 0.13),   # limp, check
    (8,    1, (0.30, 1.00), (0.05, 0.85), 0.04),   # minimum raise, call
    (12,   1, (0.30, 1.00), (0.10, 0.85), 0.40),   # raise to 6, call
    (12,   0, (0.10, 0.30), (0.70, 1.00), 0.03),   # limp, big blind raises, call
    (16,   0, (0.12, 0.30), (0.70, 1.00), 0.05),
    (16,   1, (0.35, 1.00), (0.15, 0.85), 0.05),   # raise to 8, call
    (24,   1, (0.40, 1.00), (0.25, 0.90), 0.05),
    (40,   0, (0.50, 0.96), (0.85, 1.00), 0.13),   # three-bet pot
    (40,   1, (0.50, 1.00), (0.40, 1.00), 0.02),
    (60,   0, (0.60, 1.00), (0.88, 1.00), 0.04),
    (100,  1, (0.95, 1.00), (0.90, 1.00), 0.04),   # four-bet pot
    (150,  0, (0.90, 1.00), (0.90, 1.00), 0.01),
    (240,  1, (0.90, 1.00), (0.90, 1.00), 0.01),
)


# ------------------------------------------------------------------ pool

def load_preflop():
    with open(os.path.join(TABLES, "preflop.json")) as f:
        return json.load(f)


def pool_job(args):
    """Sample deals and compute both players' strength on every street."""
    n, seed = args
    rng = random.Random(seed)
    pre = load_preflop()
    e2, weights, quantiles = pre["e2"], pre["weights"], pre["quantiles"]
    cum = []
    total = 0.0
    for sc in SCENARIOS:
        total += sc[4]
        cum.append(total)
    deck = list(range(52))
    out = []
    while len(out) < n:
        x = rng.random() * total
        si = 0
        while cum[si] < x:
            si += 1
        _, _, btn_rng, bb_rng, _ = SCENARIOS[si]
        # Player 0 is the big blind (first to act after the flop), player 1 the button.
        while True:
            bb = rng.sample(deck, 3)
            p = pl.percentile(pl.preflop_strength(bb, e2, weights), quantiles)
            if bb_rng[0] <= p <= bb_rng[1]:
                break
        rest = [c for c in deck if c not in bb]
        while True:
            btn = rng.sample(rest, 3)
            p = pl.percentile(pl.preflop_strength(btn, e2, weights), quantiles)
            if btn_rng[0] <= p <= btn_rng[1]:
                break
        board = rng.sample([c for c in rest if c not in btn], 5)
        flop = board[:3]
        holes = (bb, btn)
        feq, keeps, discards = [], [], []
        for h in holes:
            eqs = pl.flop_keep_equities(h, flop, N_FLOP_SAMPLES, rng)
            d = max(range(3), key=lambda i: eqs[i])
            feq.append(eqs[d])
            discards.append(h[d])
            keeps.append([c for i, c in enumerate(h) if i != d])
        teq, req = [], []
        for i in (0, 1):
            opp_range, unseen = pl.build_opp_range(holes[i], flop, discards[1 - i])
            teq.append(pl.turn_equity(keeps[i], board[:4], opp_range, unseen, rng,
                                      rivers_per_pair=TURN_RIVERS))
            req.append(pl.river_strength(keeps[i], board, opp_range))
        sign = pl.showdown_sign(keeps[0], keeps[1], board)
        deal = (si, feq[0], teq[0], req[0], feq[1], teq[1], req[1], sign)
        if DRAW:
            deal += (pl.draw_flag(keeps[0], flop), pl.draw_flag(keeps[0], board[:4]),
                     pl.draw_flag(keeps[1], flop), pl.draw_flag(keeps[1], board[:4]))
        out.append(deal)
    return out


def deal_draws(d):
    """Flop and turn draw flags of player 0 and player 1 (none in pools without them)."""
    if len(d) >= 12:
        return ((d[8], d[9]), (d[10], d[11]))
    return ((False, False), (False, False))


def bucket_for(st, eq, draw, edges, edges2):
    """Strength bucket on street st (0 flop, 1 turn, 2 river)."""
    if edges2 is not None and st < 2:
        return pl.bucket2(eq, draw, edges2[st][0], edges2[st][1])
    return pl.bucket_of(eq, edges[st])


def draw_edges(deals):
    """Equity cut points of made hands and of draws, for the flop and the turn."""
    out = []
    for st, col in ((0, 1), (1, 2)):
        made, draw = [], []
        for d in deals:
            for eq, flag in ((d[col], d[8 + st]), (d[col + 3], d[10 + st])):
                (draw if flag else made).append(eq)
        made.sort()
        draw.sort()
        out.append([[made[int(q * len(made))] for q in pl.MADE_QUANTILES],
                    [draw[int(q * len(draw))] for q in pl.DRAW_QUANTILES]])
        print("  %-5s draws: %.1f%% of hands" % (STREET_NAMES[st],
                                                 100.0 * len(draw) / (len(made) + len(draw))))
    return out


def stage_pool(args):
    os.makedirs(WORK, exist_ok=True)
    t0 = time.time()
    w = args.workers
    per = args.deals // w
    with mp.get_context("spawn").Pool(w) as pool:
        parts = pool.map(pool_job, [(per, 500 + i) for i in range(w)])
    deals = [d for p in parts for d in p]
    edges = []
    for col in (1, 2, 3):
        vals = sorted([d[col] for d in deals] + [d[col + 3] for d in deals])
        edges.append([vals[int(q * len(vals))] for q in BUCKET_QUANTILES])
    data = {"deals": deals, "edges": edges}
    if DRAW:
        data["edges2"] = draw_edges(deals)
    with open(POOL_FILE, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    print("pool: %d deals in %.0fs" % (len(deals), time.time() - t0))
    for name, e in zip(STREET_NAMES, edges):
        print("  %-5s bucket edges: %s" % (name, " ".join("%.3f" % v for v in e)))


# ----------------------------------------------------------------- MCCFR

class Node(object):
    __slots__ = ("actor", "acts", "kids", "hist", "slot")

    def __init__(self, actor, acts, hist):
        self.actor = actor
        self.acts = acts
        self.hist = hist
        self.kids = []
        self.slot = {}


def build_tree(P):
    """Betting tree of one street that starts with pot P. Leaves are tuples:
    (0, chips the folder put in on this street) or (1, chips each put in, last aggressor)."""
    S = pl.STACK - P // 2

    def mk(actor, bets, nraise, hist, lastagg):
        acts = pl.abs_actions(P, S, bets[actor], bets[1 - actor], nraise)
        node = Node(actor, acts, hist)
        for a in acts:
            if a == "x":
                kid = mk(1, bets, nraise, "x", -1) if hist == "" else (1, 0, -1)
            elif a == "f":
                kid = (0, bets[actor])
            elif a == "c":
                kid = (1, bets[1 - actor], lastagg)
            else:
                nb = list(bets)
                nb[actor] = pl.abs_amount(a, P, S, bets[actor], bets[1 - actor])
                kid = mk(1 - actor, nb, nraise + 1, hist + a, actor)
            node.kids.append(kid)
        return node

    return mk(0, (0, 0), 0, "", -1)


# Worker state.
POOL = None          # list of (pot, lastagg, buckets0, buckets1, sign)
REG = {}             # (street, node key) -> one regret row per bucket (frozen during a round)
DREG = {}            # same shape, regret collected in this round
STR = {}             # same shape, strategy sums collected in this round
CNT = {}             # (street, node key) -> regret updates per bucket (how well a row is trained)
TREES = {}
BK = None            # buckets of the current deal: (player 0, player 1)
SIGN = 0             # showdown result of the current deal for player 0
RND = random.random


def worker_init():
    global POOL
    with open(POOL_FILE, "rb") as f:
        data = pickle.load(f)
    edges = data["edges"]
    edges2 = data.get("edges2")
    POOL = []
    for d in data["deals"]:
        si, f0, t0, r0, f1, t1, r1, sign = d[:8]
        (fd0, td0), (fd1, td1) = deal_draws(d)
        sc = SCENARIOS[si]
        b0 = (bucket_for(0, f0, fd0, edges, edges2), bucket_for(1, t0, td0, edges, edges2),
              pl.bucket_of(r0, edges[2]))
        b1 = (bucket_for(0, f1, fd1, edges, edges2), bucket_for(1, t1, td1, edges, edges2),
              pl.bucket_of(r1, edges[2]))
        POOL.append((sc[0], sc[1], b0, b1, sign))


def street(st, P, lastagg, tr):
    root = TREES.get(P)
    if root is None:
        root = TREES[P] = build_tree(P)
    return walk(root, st, P, lastagg, tr)


def walk(node, st, P, lastagg, tr):
    actor = node.actor
    n = len(node.acts)
    slot = node.slot.get(st * 4 + lastagg + 1)
    if slot is None:
        flag = 0 if lastagg < 0 else (1 if lastagg == actor else 2)
        key = (st, pl.node_key(pl.pot_class(P), flag, node.hist, node.acts))
        dreg = DREG.get(key)
        if dreg is None:
            dreg = DREG[key] = [[0.0] * n for _ in range(NB)]
            STR[key] = [[0.0] * n for _ in range(NB)]
            CNT[key] = [0] * NB
        slot = node.slot[st * 4 + lastagg + 1] = ([None] * NB, dreg, STR[key], CNT[key],
                                                  REG.get(key))
    b = BK[actor][st]
    strat = slot[0][b]
    if strat is None:
        # Regret matching on the regrets as they stood at the start of the round.
        regrows = slot[4]
        tot = 0.0
        if regrows is not None:
            reg = regrows[b]
            for x in reg:
                if x > 0:
                    tot += x
        if tot > 0:
            strat = [x / tot if x > 0 else 0.0 for x in reg]
        else:
            strat = [1.0 / n] * n
        slot[0][b] = strat
    kids = node.kids
    half = P // 2

    if actor == tr:
        util = 0.0
        us = [0.0] * n
        for i in range(n):
            kid = kids[i]
            if kid.__class__ is Node:
                u = walk(kid, st, P, lastagg, tr)
            elif kid[0] == 0:
                u = -(half + kid[1])                    # we fold
            else:
                m = half + kid[1]
                if st == 2 or m >= pl.STACK:
                    u = SIGN * m if tr == 0 else -SIGN * m
                else:
                    u = street(st + 1, P + 2 * kid[1], kid[2], tr)
            us[i] = u
            util += strat[i] * u
        dreg = slot[1][b]
        for i in range(n):
            dreg[i] += us[i] - util
        slot[3][b] += 1
        return util

    srow = slot[2][b]
    for i in range(n):
        srow[i] += strat[i]
    x = RND()
    i = 0
    acc = strat[0]
    while acc < x and i < n - 1:
        i += 1
        acc += strat[i]
    kid = kids[i]
    if kid.__class__ is Node:
        return walk(kid, st, P, lastagg, tr)
    if kid[0] == 0:
        return half + kid[1]                            # the opponent folds
    m = half + kid[1]
    if st == 2 or m >= pl.STACK:
        return SIGN * m if tr == 0 else -SIGN * m
    return street(st + 1, P + 2 * kid[1], kid[2], tr)


def round_job(args):
    """One minibatch of MCCFR. The strategy is frozen at the regrets handed in, so the
    regret collected by all workers in a round adds up to one proper CFR iteration."""
    global REG, DREG, STR, CNT, TREES, BK, SIGN, RND
    reg_bytes, seed, n_deals = args
    REG = pickle.loads(reg_bytes)
    DREG = {}
    STR = {}
    CNT = {}
    TREES = {}
    rng = random.Random(seed)
    RND = rng.random
    npool = len(POOL)
    for _ in range(n_deals):
        P, agg, b0, b1, sign = POOL[int(rng.random() * npool)]
        BK = (b0, b1)
        SIGN = sign
        street(0, P, agg, 0)
        street(0, P, agg, 1)
    return pickle.dumps((DREG, STR, CNT), protocol=pickle.HIGHEST_PROTOCOL)


def add_into(dst, src):
    for k, rows in src.items():
        cur = dst.get(k)
        if cur is None:
            dst[k] = [row[:] for row in rows]
        else:
            for r, s in zip(cur, rows):
                for i, v in enumerate(s):
                    r[i] += v


def stage_train(args):
    t0 = time.time()
    reg, strat, cnt, start = {}, {}, {}, 0
    if args.resume and os.path.exists(CKPT_FILE):
        with open(CKPT_FILE, "rb") as f:
            ck = pickle.load(f)
        reg, strat, cnt, start = ck["reg"], ck["str"], ck["cnt"], ck["rounds"]
        print("resuming after round %d" % start)
    w = args.workers
    with mp.get_context("spawn").Pool(w, initializer=worker_init) as pool:
        for t in range(start + 1, start + args.rounds + 1):
            snap = pickle.dumps(reg, protocol=pickle.HIGHEST_PROTOCOL)
            jobs = [(snap, 100000 * t + i, args.deals_per_round) for i in range(w)]
            for res in pool.map(round_job, jobs):
                d_reg, d_str, d_cnt = pickle.loads(res)
                add_into(reg, d_reg)
                add_into(strat, d_str)
                for k, row in d_cnt.items():
                    cur = cnt.get(k)
                    if cur is None:
                        cnt[k] = row[:]
                    else:
                        for i, v in enumerate(row):
                            cur[i] += v
            # Linear CFR: later rounds weigh more, so early noise fades out.
            f = t / (t + 1.0)
            for table in (reg, strat):
                for rows in table.values():
                    for row in rows:
                        for i in range(len(row)):
                            row[i] *= f
            if t % 100 == 0 or t == start + args.rounds:
                with open(CKPT_FILE, "wb") as fh:
                    pickle.dump({"reg": reg, "str": strat, "cnt": cnt, "rounds": t}, fh,
                                protocol=pickle.HIGHEST_PROTOCOL)
                print("round %3d  nodes %5d  deals %8d  %.0fs"
                      % (t, len(reg), (t - start) * w * args.deals_per_round, time.time() - t0),
                      flush=True)


# ---------------------------------------------------------------- export

def monotone_calls(rows, weights):
    """For fold-or-call nodes: make the calling frequency non-decreasing in hand strength
    (weighted pool-adjacent-violators). A stronger hand never does worse by calling, so
    any dip is sampling noise."""
    blocks = []                                   # [call share, weight, bucket count]
    idx = [b for b in range(len(rows)) if rows[b] is not None]
    for b in idx:
        blocks.append([rows[b][1] / 100.0, max(weights[b], 1e-9), 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, w2, n2 = blocks.pop()
            v1, w1, n1 = blocks.pop()
            blocks.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, n1 + n2])
    pos = 0
    for v, _, n in blocks:
        for _ in range(n):
            call = int(round(100 * v))
            rows[idx[pos]] = [100 - call, call]
            pos += 1


def collect_river_ranges(ck, pool, n, seed=1):
    """Play pool deals with the average strategy and record which strength buckets each
    player still holds when the river starts, by pot class and by who bet last on the
    turn. The bot's real-time river solver starts from these ranges.
    Returns {"pot class|last aggressor": [big blind's 16 masses, button's 16 masses]}."""
    strat, edges, deals = ck["str"], pool["edges"], pool["deals"]
    rng = random.Random(seed)
    rnd = rng.random
    out = {}
    for _ in range(n):
        deal = deals[int(rnd() * len(deals))]
        si, f0, t0, r0, f1, t1, r1, _sign = deal[:8]
        draws = deal_draws(deal)
        P, lastagg = SCENARIOS[si][0], SCENARIOS[si][1]
        eqs = ((f0, t0, r0), (f1, t1, r1))
        alive = True
        for st in range(2):
            S = pl.STACK - P // 2
            bets = [0, 0]
            nraise = 0
            hist = ""
            actor = 0
            agg_now = -1
            while True:
                acts = pl.abs_actions(P, S, bets[actor], bets[1 - actor], nraise)
                b = bucket_for(st, eqs[actor][st], draws[actor][st], edges, pool.get("edges2"))
                flag = 0 if lastagg < 0 else (1 if lastagg == actor else 2)
                rows = strat.get((st, pl.node_key(pl.pot_class(P), flag, hist, acts)))
                i = int(rnd() * len(acts))
                if rows is not None:
                    row = rows[b]
                    tot = sum(row)
                    if tot > 0:
                        x = rnd() * tot
                        i = 0
                        acc = row[0]
                        while acc < x and i < len(row) - 1:
                            i += 1
                            acc += row[i]
                a = acts[i]
                if a == "f":
                    alive = False
                    break
                if a == "c":
                    m = bets[1 - actor]
                    break
                if a == "x":
                    if hist == "":
                        hist = "x"
                        actor = 1
                        continue
                    m = 0
                    agg_now = -1
                    break
                bets[actor] = pl.abs_amount(a, P, S, bets[actor], bets[1 - actor])
                nraise += 1
                hist += a
                agg_now = actor
                actor = 1 - actor
            if not alive or P // 2 + m >= pl.STACK:
                alive = False
                break
            P += 2 * m
            lastagg = agg_now
        if alive:
            rec = out.setdefault("%d|%d" % (pl.pot_class(P), lastagg),
                                 [[0] * NB, [0] * NB])
            rec[0][pl.bucket_of(r0, edges[2])] += 1
            rec[1][pl.bucket_of(r1, edges[2])] += 1
    return out


def stage_export(args):
    with open(CKPT_FILE, "rb") as f:
        ck = pickle.load(f)
    with open(POOL_FILE, "rb") as f:
        pool_data = pickle.load(f)
    edges = pool_data["edges"]
    reg, strat, cnt = ck["reg"], ck["str"], ck["cnt"]
    river_ranges = collect_river_ranges(ck, pool_data, args.range_playouts)
    os.makedirs(TABLES, exist_ok=True)
    total_bytes = 0
    for st, name in enumerate(STREET_NAMES):
        nodes = {}
        thin = rows_total = 0
        for (s, key), srows in strat.items():
            if s != st:
                continue
            rrows = reg.get((s, key))
            visits = cnt.get((s, key), [0] * NB)
            out_s, out_r = [], []
            for b in range(NB):
                mass = sum(srows[b])
                rows_total += 1
                if visits[b] < args.min_visits or mass <= 0:
                    out_s.append(None)       # too few visits: the bot uses its defence rules here
                    thin += 1
                else:
                    out_s.append([int(round(100.0 * v / mass)) for v in srows[b]])
                out_r.append([int(round(v)) for v in rrows[b]] if rrows else None)
            if key.endswith(":fc"):
                monotone_calls(out_s, visits)
            if any(r is not None for r in out_s):
                nodes[key] = {"s": out_s, "r": out_r, "n": visits}
        data = {
            "about": "MCCFR tables for the %s. Key = pot class, last aggressor "
                     "(0 none, 1 me, 2 opponent) : actions so far : available actions. "
                     "s = average strategy in percent per strength bucket (null = too few "
                     "visits), r = cumulative regret per bucket in chips, n = regret "
                     "updates per bucket." % name,
            "street": name,
            "rounds": ck["rounds"],
            "buckets": NB,
            "edges": [round(v, 4) for v in edges[st]],
            "pot_edges": list(pl.POT_EDGES),
            "nodes": nodes,
        }
        if pool_data.get("edges2") and st < 2:
            data["edges_made"] = [round(v, 4) for v in pool_data["edges2"][st][0]]
            data["edges_draw"] = [round(v, 4) for v in pool_data["edges2"][st][1]]
        if st == 2:
            data["ranges_about"] = ("ranges: strength buckets each player holds when the river "
                                    "starts. Key = pot class|last aggressor on the turn (-1 "
                                    "nobody, 0 big blind, 1 button); value = [big blind, button].")
            data["ranges"] = river_ranges
        path = os.path.join(TABLES, name + ".json")
        with open(path, "w") as f:
            json.dump(data, f, separators=(",", ":"), sort_keys=True)
        size = os.path.getsize(path)
        total_bytes += size
        print("%-5s %5d nodes, %5d of %5d bucket rows too thin, %8d bytes"
              % (name, len(nodes), thin, rows_total, size))
    total_bytes += os.path.getsize(os.path.join(TABLES, "preflop.json"))
    print("all tables: %.2f MB (limit 5 MB)" % (total_bytes / 1e6))
    if total_bytes > 5000000:
        sys.exit("tables exceed 5 MB")


def stage_rebucket(args):
    """Recompute the bucket edges of an existing pool after pokerlib.BUCKET_QUANTILES
    changed. The pool stores raw strengths, so no deals need to be sampled again."""
    with open(POOL_FILE, "rb") as f:
        data = pickle.load(f)
    deals = data["deals"]
    edges = []
    for col in (1, 2, 3):
        vals = sorted([d[col] for d in deals] + [d[col + 3] for d in deals])
        edges.append([vals[int(q * len(vals))] for q in BUCKET_QUANTILES])
    data["edges"] = edges
    with open(POOL_FILE, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    print("rebucketed %d deals into %d buckets per street" % (len(deals), NB))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("pool", "rebucket", "train", "export", "all"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--deals", type=int, default=800000, help="deals in the pool")
    ap.add_argument("--rounds", type=int, default=3000, help="CFR iterations")
    ap.add_argument("--deals-per-round", type=int, default=3000, help="per worker")
    ap.add_argument("--resume", action="store_true", help="continue from the checkpoint")
    ap.add_argument("--range-playouts", type=int, default=1500000,
                    help="playouts used to measure the river starting ranges")
    ap.add_argument("--min-visits", type=int, default=1000,
                    help="bucket rows with fewer regret updates are left empty")
    args = ap.parse_args()
    if args.stage in ("pool", "all"):
        stage_pool(args)
    if args.stage == "rebucket":
        stage_rebucket(args)
    if args.stage in ("train", "all"):
        stage_train(args)
    if args.stage in ("export", "all"):
        stage_export(args)


if __name__ == "__main__":
    main()
