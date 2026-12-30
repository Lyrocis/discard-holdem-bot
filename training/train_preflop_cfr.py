"""
MCCFR for the preflop betting round of Discard Hold'em.

The preflop tree is solved with the same minibatch external-sampling MCCFR as
the later streets. A hand is described by its strength bucket: the percentile
of the three-card hand, computed from the ranking of its three two-card
combinations (tables/preflop.json). When a preflop line ends in a call, the
rest of the hand is played out with the already trained flop, turn and river
strategy (training/work/checkpoint.pkl), so the preflop strategy is trained
against what the bot really does after the flop. An all-in that is called
goes straight to the showdown.

    python3 training/train_preflop_cfr.py pool     # sample deals (any two hands)
    python3 training/train_preflop_cfr.py train    # solve, write tables/preflop_strategy.json
    python3 training/train_preflop_cfr.py all

Tree (chips are raise-to amounts; the big blind counts as the first raise, so
three more are allowed):
    button:     fold, limp, raise to 6, all-in
    big blind:  over a limp  check, raise to 8, all-in
                over a raise fold, call, re-raise (3.3x), all-in
    then 2.5x re-raises until the cap, with all-in always available.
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
sys.path.insert(0, os.path.join(ROOT, os.environ.get("BOT_DIR", "mccfr_bot")))
sys.path.insert(0, os.path.join(ROOT, "training"))

import pokerlib as pl      # noqa: E402
import train_mccfr as tm   # noqa: E402

POOL_FILE = os.path.join(tm.WORK, "preflop_pool.pkl")
CKPT_FILE = os.path.join(tm.WORK, "preflop_checkpoint.pkl")
OUT = os.path.join(tm.TABLES, "preflop_strategy.json")
NPB = pl.NUM_PREFLOP_BUCKETS
MIN_VISITS = 1000          # postflop rows with fewer regret updates fall back to rules


# ------------------------------------------------------------------ pool

def pool_job(args):
    n, seed = args
    rng = random.Random(seed)
    pre = tm.load_preflop()
    e2, weights, quantiles = pre["e2"], pre["weights"], pre["quantiles"]
    deck = list(range(52))
    out = []
    for _ in range(n):
        d = rng.sample(deck, 11)
        holes = (d[0:3], d[3:6])                 # player 0 big blind, player 1 button
        board = d[6:11]
        flop = board[:3]
        pct = [pl.percentile(pl.preflop_strength(h, e2, weights), quantiles) for h in holes]
        feq, keeps, discards = [], [], []
        for h in holes:
            eqs = pl.flop_keep_equities(h, flop, tm.N_FLOP_SAMPLES, rng)
            k = max(range(3), key=lambda i: eqs[i])
            feq.append(eqs[k])
            discards.append(h[k])
            keeps.append([c for i, c in enumerate(h) if i != k])
        teq, req = [], []
        for i in (0, 1):
            opp_range, unseen = pl.build_opp_range(holes[i], flop, discards[1 - i])
            teq.append(pl.turn_equity(keeps[i], board[:4], opp_range, unseen, rng,
                                      rivers_per_pair=tm.TURN_RIVERS))
            req.append(pl.river_strength(keeps[i], board, opp_range))
        sign = pl.showdown_sign(keeps[0], keeps[1], board)
        deal = (pl.preflop_bucket(pct[0]), pl.preflop_bucket(pct[1]),
                feq[0], teq[0], req[0], feq[1], teq[1], req[1], sign)
        if tm.DRAW:
            deal += (pl.draw_flag(keeps[0], flop), pl.draw_flag(keeps[0], board[:4]),
                     pl.draw_flag(keeps[1], flop), pl.draw_flag(keeps[1], board[:4]))
        out.append(deal)
    return out


def stage_pool(args):
    t0 = time.time()
    w = args.workers
    with mp.get_context("spawn").Pool(w) as pool:
        parts = pool.map(pool_job, [(args.deals // w, 900 + i) for i in range(w)])
    deals = [d for p in parts for d in p]
    with open(POOL_FILE, "wb") as f:
        pickle.dump(deals, f, protocol=pickle.HIGHEST_PROTOCOL)
    print("preflop pool: %d deals in %.0fs" % (len(deals), time.time() - t0))


# ------------------------------------------------- postflop continuation

POST_STR = None
POST_CNT = None
EDGES = None
EDGES2 = None
NO_DRAWS = ((False, False), (False, False))
RND = random.random


def post_rules(eq, rank, acts, P, b_me, b_opp):
    """The bot's rules for rows the tables do not cover (bot.rule_action)."""
    to_call = b_opp - b_me
    pot = P + b_me + b_opp
    if to_call <= 0:
        if len(acts) == 1:
            return "x"
        if rank >= 0.90:
            want = "p"
        elif rank >= 0.70:
            want = "h"
        elif rank < 0.10 and RND() < 0.30:
            want = "h"
        else:
            return "x"
        return want if want in acts else ("h" if "h" in acts else "a")
    odds = to_call / float(pot + to_call)
    if len(acts) > 2 and rank >= 0.95:
        return "r" if "r" in acts else "a"
    if eq >= 1.6 * odds + 0.02 or rank >= 0.9 * b_opp / float(pot):
        return "c"
    return "f"


def play_postflop(P, lastagg, eqs, sign, draws=NO_DRAWS):
    """Play flop, turn and river with the trained average strategy for both players.
    Returns the chips won by player 0 (the big blind)."""
    for st in range(3):
        S = pl.STACK - P // 2
        bets = [0, 0]
        nraise = 0
        hist = ""
        actor = 0
        agg_now = -1
        while True:
            acts = pl.abs_actions(P, S, bets[actor], bets[1 - actor], nraise)
            eq = eqs[actor][st]
            b = tm.bucket_for(st, eq, draws[actor][st] if st < 2 else False, EDGES, EDGES2)
            flag = 0 if lastagg < 0 else (1 if lastagg == actor else 2)
            key = (st, pl.node_key(pl.pot_class(P), flag, hist, acts))
            a = None
            rows = POST_STR.get(key)
            if rows is not None and POST_CNT[key][b] >= MIN_VISITS:
                row = rows[b]
                tot = sum(row)
                if tot > 0:
                    x = RND() * tot
                    i = 0
                    acc = row[0]
                    while acc < x and i < len(row) - 1:
                        i += 1
                        acc += row[i]
                    a = acts[i]
            if a is None:
                a = post_rules(eq, pl.bucket_percentile(b), acts, P, bets[actor], bets[1 - actor])
            if a == "f":
                lost = P // 2 + bets[actor]
                return -lost if actor == 0 else lost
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
        half = P // 2 + m
        if st == 2 or half >= pl.STACK:
            return sign * half
        P += 2 * m
        lastagg = agg_now
    raise AssertionError


# ---------------------------------------------------------------- MCCFR

class PNode(object):
    __slots__ = ("actor", "acts", "kids", "hist")


def build_preflop_tree():
    """Leaves: ('F', folder, chips the folder loses), ('P', pot, last raiser) for a call
    that goes to the flop, ('A',) for a called all-in."""
    def mk(hist):
        acts = pl.preflop_actions(hist)
        node = PNode()
        node.hist = hist
        node.acts = acts
        node.actor = pl.preflop_actor(hist)           # 1 button, 0 big blind
        node.kids = []
        bets = pl.preflop_bets(hist)                  # [big blind, button]
        me = node.actor
        last = pl.preflop_last_raiser(hist)
        for a in acts:
            if a == "f":
                kid = ("F", me, bets[me])
            elif a == "x":
                kid = ("P", 2 * bets[0], -1)
            elif a == "c":
                if hist == "":
                    kid = mk("c")                     # limp: the big blind still acts
                elif bets[1 - me] >= pl.STACK:
                    kid = ("A",)
                else:
                    kid = ("P", 2 * bets[1 - me], last)
            else:
                kid = mk(hist + a)
            node.kids.append(kid)
        return node
    return mk("")


POOL = None
ROOT_NODE = None
REG = {}
DREG = {}
STR = {}
CNT = {}
STRAT = {}
DEAL = None


def worker_init():
    global POOL, POST_STR, POST_CNT, EDGES, EDGES2, ROOT_NODE
    with open(POOL_FILE, "rb") as f:
        POOL = pickle.load(f)
    with open(tm.CKPT_FILE, "rb") as f:
        ck = pickle.load(f)
    POST_STR, POST_CNT = ck["str"], ck["cnt"]
    with open(tm.POOL_FILE, "rb") as f:
        pool_data = pickle.load(f)
    EDGES = pool_data["edges"]
    EDGES2 = pool_data.get("edges2")
    ROOT_NODE = build_preflop_tree()


def leaf_value(kid, tr):
    """Chips won by the traverser at a leaf."""
    if kid[0] == "F":
        return -kid[2] if kid[1] == tr else kid[2]
    b0, b1, f0, t0, r0, f1, t1, r1, sign = DEAL[:9]
    draws = ((DEAL[9], DEAL[10]), (DEAL[11], DEAL[12])) if len(DEAL) >= 13 else NO_DRAWS
    if kid[0] == "A":
        u0 = sign * pl.STACK
    else:
        u0 = play_postflop(kid[1], kid[2], ((f0, t0, r0), (f1, t1, r1)), sign, draws)
    return u0 if tr == 0 else -u0


def walk(node, tr):
    actor = node.actor
    n = len(node.acts)
    b = DEAL[actor]
    key = (node.hist, b)
    strat = STRAT.get(key)
    if strat is None:
        rows = REG.get(node.hist)
        tot = 0.0
        if rows is not None:
            reg = rows[b]
            for x in reg:
                if x > 0:
                    tot += x
        strat = [x / tot if x > 0 else 0.0 for x in reg] if tot > 0 else [1.0 / n] * n
        STRAT[key] = strat
        if node.hist not in DREG:
            DREG[node.hist] = [[0.0] * n for _ in range(NPB)]
            STR[node.hist] = [[0.0] * n for _ in range(NPB)]
            CNT[node.hist] = [0] * NPB
    if actor == tr:
        us = []
        util = 0.0
        for i, kid in enumerate(node.kids):
            u = walk(kid, tr) if kid.__class__ is PNode else leaf_value(kid, tr)
            us.append(u)
            util += strat[i] * u
        dreg = DREG[node.hist][b]
        for i in range(n):
            dreg[i] += us[i] - util
        CNT[node.hist][b] += 1
        return util
    srow = STR[node.hist][b]
    for i in range(n):
        srow[i] += strat[i]
    x = RND()
    i = 0
    acc = strat[0]
    while acc < x and i < n - 1:
        i += 1
        acc += strat[i]
    kid = node.kids[i]
    return walk(kid, tr) if kid.__class__ is PNode else leaf_value(kid, tr)


def round_job(args):
    global REG, DREG, STR, CNT, STRAT, DEAL, RND
    reg, seed, n_deals = args
    REG, DREG, STR, CNT, STRAT = reg, {}, {}, {}, {}
    rng = random.Random(seed)
    RND = rng.random
    npool = len(POOL)
    for _ in range(n_deals):
        DEAL = POOL[int(rng.random() * npool)]
        walk(ROOT_NODE, 0)
        walk(ROOT_NODE, 1)
    return DREG, STR, CNT


def stage_train(args):
    t0 = time.time()
    reg, strat, cnt = {}, {}, {}
    w = args.workers
    with mp.get_context("spawn").Pool(w, initializer=worker_init) as pool:
        for t in range(1, args.rounds + 1):
            jobs = [(reg, 700000 * t + i, args.deals_per_round) for i in range(w)]
            for d_reg, d_str, d_cnt in pool.map(round_job, jobs):
                tm.add_into(reg, d_reg)
                tm.add_into(strat, d_str)
                for k, row in d_cnt.items():
                    cur = cnt.setdefault(k, [0] * NPB)
                    for i, v in enumerate(row):
                        cur[i] += v
            f = t / (t + 1.0)                     # linear CFR weighting
            for table in (reg, strat):
                for rows in table.values():
                    for row in rows:
                        for i in range(len(row)):
                            row[i] *= f
            if t % 100 == 0 or t == args.rounds:
                print("round %4d  %.0fs" % (t, time.time() - t0), flush=True)
    with open(CKPT_FILE, "wb") as f:
        pickle.dump({"reg": reg, "str": strat, "cnt": cnt, "rounds": args.rounds}, f)
    nodes = {}
    for hist, srows in strat.items():
        out = []
        for b in range(NPB):
            mass = sum(srows[b])
            out.append([int(round(100.0 * v / mass)) for v in srows[b]]
                       if mass > 0 and cnt[hist][b] >= 200 else None)
        nodes[hist] = {"a": pl.preflop_actions(hist), "s": out,
                       "r": [[int(round(v)) for v in row] for row in reg[hist]],
                       "n": cnt[hist]}
    data = {
        "about": "MCCFR strategy for the preflop round. Key = actions so far, button first "
                 "(c limp or call, r raise, a all-in). a = available actions, s = average "
                 "strategy in percent per strength bucket (bucket 0 weakest), r = cumulative "
                 "regret in chips, n = regret updates. Buckets are percentiles of the "
                 "three-card hand strength; edges are in pokerlib.PREFLOP_EDGES.",
        "rounds": args.rounds,
        "edges": list(pl.PREFLOP_EDGES),
        "nodes": nodes,
    }
    with open(OUT, "w") as f:
        json.dump(data, f, separators=(",", ":"), sort_keys=True)
    print("wrote %s (%d bytes)" % (OUT, os.path.getsize(OUT)))
    for hist in sorted(nodes, key=lambda h: (len(h), h)):
        rows = nodes[hist]["s"]
        print("%-5s %-4s %s" % (hist or "-", nodes[hist]["a"],
              " ".join("/".join("%d" % v for v in r) if r else "-" for r in rows)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("pool", "train", "all"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--deals", type=int, default=600000)
    ap.add_argument("--rounds", type=int, default=1000)
    ap.add_argument("--deals-per-round", type=int, default=3000, help="per worker")
    args = ap.parse_args()
    if args.stage in ("pool", "all"):
        stage_pool(args)
    if args.stage in ("train", "all"):
        stage_train(args)


if __name__ == "__main__":
    main()
