"""
pokerlib.py - shared core of the Discard Hold'em MCCFR bot.

Used by bot.py at match time and by the scripts in training/ when the tables
are built, so both sides compute hand strength in exactly the same way.

Contents
  1. Cards and the hand evaluators (eval5, eval6, eval7)
  2. Equity routines (flop keep equity, turn equity, river strength)
  3. Discard reading (weights for the opponent's kept cards)
  4. Betting abstraction shared by the trainer and the bot
  5. Preflop strength from the three two-card combinations

Standard library only. Runs on Python 3.9+ (the tournament uses 3.11).
"""

from bisect import bisect_right

# ---------------------------------------------------------------- 1. cards

RANKS = "23456789TJQKA"
SUITS = "shdc"
CARD_STR = [r + s for r in RANKS for s in SUITS]          # id = rank * 4 + suit
CARD_ID = {s: i for i, s in enumerate(CARD_STR)}

RK = [5 ** (c >> 2) for c in range(52)]    # rank key: sums are unique per rank multiset
SK = [8 ** (c & 3) for c in range(52)]     # suit key: octal digits are suit counts
BIT = [1 << (c >> 2) for c in range(52)]   # rank bit
SUIT = [c & 3 for c in range(52)]
RANK = [c >> 2 for c in range(52)]

CAT_SHIFT = 20
HAND_NAMES = ("high card", "one pair", "two pair", "three of a kind", "straight",
              "flush", "full house", "four of a kind", "straight flush")


def cards_to_ids(cards):
    return [CARD_ID[c] for c in cards]


def _build_straight_hi():
    """STRAIGHT_HI[mask] = 1 + top rank of the best straight in a 13-bit rank mask, else 0."""
    runs = [(0x100F, 3)]                       # A-2-3-4-5: the five plays as the top card
    for hi in range(4, 13):
        runs.append((0x1F << (hi - 4), hi))
    table = [0] * 8192
    for m in range(8192):
        best = 0
        for bits, hi in runs:
            if m & bits == bits:
                best = hi + 1
        table[m] = best
    return table


STRAIGHT_HI = _build_straight_hi()


def _build_flush_val():
    """FLUSH_VAL[mask] = hand value of the suited ranks in mask (0 if fewer than five)."""
    table = [0] * 8192
    for m in range(8192):
        ranks = [r for r in range(12, -1, -1) if m >> r & 1]
        if len(ranks) < 5:
            continue
        sh = STRAIGHT_HI[m]
        if sh:
            table[m] = (8 << CAT_SHIFT) | ((sh - 1) << 16)
        else:
            a, b, c, d, e = ranks[:5]
            table[m] = (5 << CAT_SHIFT) | (a << 16) | (b << 12) | (c << 8) | (d << 4) | e
    return table


FLUSH_VAL = _build_flush_val()


def _build_suit_tables():
    flush_suit = [-1] * 4096      # suit holding five or more cards
    three_suit = [-1] * 4096      # suit holding three or more cards (five-card boards)
    four_flush = [False] * 4096   # some suit holds exactly four cards
    for sk in range(4096):
        counts = (sk & 7, sk >> 3 & 7, sk >> 6 & 7, sk >> 9 & 7)
        for s in range(4):
            if counts[s] >= 5:
                flush_suit[sk] = s
            if counts[s] >= 3 and three_suit[sk] < 0:
                three_suit[sk] = s
            if counts[s] == 4:
                four_flush[sk] = True
    return flush_suit, three_suit, four_flush


FLUSH_SUIT, THREE_SUIT, FOUR_FLUSH = _build_suit_tables()


def _nf_value(counts):
    """Best five-card value of a rank multiset (5 to 7 cards), ignoring flushes."""
    quads, trips, pairs, singles = [], [], [], []
    mask = 0
    for r in range(12, -1, -1):
        c = counts[r]
        if c:
            mask |= 1 << r
            if c == 1:
                singles.append(r)
            elif c == 2:
                pairs.append(r)
            elif c == 3:
                trips.append(r)
            else:
                quads.append(r)
    if quads:
        q = quads[0]
        kick = max(r for r in range(13) if counts[r] and r != q)
        return (7 << CAT_SHIFT) | (q << 16) | (kick << 12)
    if trips and (len(trips) > 1 or pairs):
        second = trips[1] if len(trips) > 1 else -1
        if pairs and pairs[0] > second:
            second = pairs[0]
        return (6 << CAT_SHIFT) | (trips[0] << 16) | (second << 12)
    sh = STRAIGHT_HI[mask]
    if sh:
        return (4 << CAT_SHIFT) | ((sh - 1) << 16)
    if trips:
        return (3 << CAT_SHIFT) | (trips[0] << 16) | (singles[0] << 12) | (singles[1] << 8)
    if len(pairs) >= 2:
        kick = singles[0] if singles else -1
        if len(pairs) > 2 and pairs[2] > kick:
            kick = pairs[2]
        return (2 << CAT_SHIFT) | (pairs[0] << 16) | (pairs[1] << 12) | (kick << 8)
    if pairs:
        return ((1 << CAT_SHIFT) | (pairs[0] << 16) | (singles[0] << 12)
                | (singles[1] << 8) | (singles[2] << 4))
    return ((singles[0] << 16) | (singles[1] << 12) | (singles[2] << 8)
            | (singles[3] << 4) | singles[4])


def _build_nf():
    """NF[sum of RK over the cards] = non-flush value, for every 5, 6 and 7 card rank multiset."""
    table = {}
    counts = [0] * 13
    powers = [5 ** r for r in range(13)]

    def rec(r, total, key):
        if r == 13:
            if total >= 5:
                table[key] = _nf_value(counts)
            return
        p = powers[r]
        for c in range(0, min(4, 7 - total) + 1):
            counts[r] = c
            rec(r + 1, total + c, key + c * p)
        counts[r] = 0

    rec(0, 0, 0)
    return table


NF = _build_nf()


def eval5(cards):
    """Value of exactly five cards (ids). Higher is better; value >> 20 is the category."""
    a, b, c, d, e = cards
    if FLUSH_SUIT[SK[a] + SK[b] + SK[c] + SK[d] + SK[e]] >= 0:
        return FLUSH_VAL[BIT[a] | BIT[b] | BIT[c] | BIT[d] | BIT[e]]
    return NF[RK[a] + RK[b] + RK[c] + RK[d] + RK[e]]


def eval7(cards):
    """Best five-card value out of exactly seven cards (ids)."""
    a, b, c, d, e, f, g = cards
    fs = FLUSH_SUIT[SK[a] + SK[b] + SK[c] + SK[d] + SK[e] + SK[f] + SK[g]]
    if fs >= 0:
        # With five suited cards among seven, no full house or quads is possible,
        # so the flush (or straight flush) is the best hand.
        m = 0
        for x in cards:
            if SUIT[x] == fs:
                m |= BIT[x]
        return FLUSH_VAL[m]
    return NF[RK[a] + RK[b] + RK[c] + RK[d] + RK[e] + RK[f] + RK[g]]


def evaluate(cards):
    """Best five-card value out of five, six or seven cards (ids)."""
    k = 0
    sk = 0
    for x in cards:
        k += RK[x]
        sk += SK[x]
    fs = FLUSH_SUIT[sk]
    if fs >= 0:
        m = 0
        for x in cards:
            if SUIT[x] == fs:
                m |= BIT[x]
        return FLUSH_VAL[m]
    return NF[k]


eval6 = evaluate


def category(value):
    return value >> CAT_SHIFT


# ------------------------------------------------------------ 2. equity

def _board_ctx(board):
    """(rank key, flush suit or -1, board rank mask in that suit) for a five-card board."""
    k = 0
    sk = 0
    for x in board:
        k += RK[x]
        sk += SK[x]
    fs = THREE_SUIT[sk]
    mb = 0
    if fs >= 0:
        for x in board:
            if SUIT[x] == fs:
                mb |= BIT[x]
    return k, fs, mb


def _val2(k, fs, mb, a, b):
    """Value of hole cards a, b on a five-card board described by _board_ctx."""
    if fs >= 0:
        m = mb
        if SUIT[a] == fs:
            m |= BIT[a]
        if SUIT[b] == fs:
            m |= BIT[b]
        fv = FLUSH_VAL[m]
        if fv:
            return fv
    return NF[k + RK[a] + RK[b]]


def flop_keep_equities(hole, flop, n, rng):
    """
    Showdown equity of each two-card keep from three hole cards on a flop.

    Returns [e0, e1, e2] where e_i is the equity after discarding hole[i].
    The opponent is dealt three unseen cards and keeps their best two at
    showdown, which is what a three-card hand is worth against us.
    """
    h0, h1, h2 = hole
    dead = {h0, h1, h2, flop[0], flop[1], flop[2]}
    deck = [c for c in range(52) if c not in dead]
    nd = len(deck)
    kf = RK[flop[0]] + RK[flop[1]] + RK[flop[2]]
    skf = SK[flop[0]] + SK[flop[1]] + SK[flop[2]]
    keeps = ((h1, h2), (h0, h2), (h0, h1))
    kk = (RK[h1] + RK[h2], RK[h0] + RK[h2], RK[h0] + RK[h1])
    w0 = w1 = w2 = 0.0
    rnd = rng.random
    nf = NF
    done = 0
    while done < n:
        o0 = deck[int(rnd() * nd)]
        o1 = deck[int(rnd() * nd)]
        o2 = deck[int(rnd() * nd)]
        t = deck[int(rnd() * nd)]
        r = deck[int(rnd() * nd)]
        if len({o0, o1, o2, t, r}) != 5:
            continue
        done += 1
        kb = kf + RK[t] + RK[r]
        fs = THREE_SUIT[skf + SK[t] + SK[r]]
        if fs < 0:
            a = nf[kb + RK[o0] + RK[o1]]
            b = nf[kb + RK[o0] + RK[o2]]
            c = nf[kb + RK[o1] + RK[o2]]
            ov = a if a > b else b
            if c > ov:
                ov = c
            m0 = nf[kb + kk[0]]
            m1 = nf[kb + kk[1]]
            m2 = nf[kb + kk[2]]
        else:
            mb = 0
            for x in (flop[0], flop[1], flop[2], t, r):
                if SUIT[x] == fs:
                    mb |= BIT[x]
            a = _val2(kb, fs, mb, o0, o1)
            b = _val2(kb, fs, mb, o0, o2)
            c = _val2(kb, fs, mb, o1, o2)
            ov = a if a > b else b
            if c > ov:
                ov = c
            m0 = _val2(kb, fs, mb, keeps[0][0], keeps[0][1])
            m1 = _val2(kb, fs, mb, keeps[1][0], keeps[1][1])
            m2 = _val2(kb, fs, mb, keeps[2][0], keeps[2][1])
        if m0 > ov:
            w0 += 1.0
        elif m0 == ov:
            w0 += 0.5
        if m1 > ov:
            w1 += 1.0
        elif m1 == ov:
            w1 += 0.5
        if m2 > ov:
            w2 += 1.0
        elif m2 == ov:
            w2 += 0.5
    return [w0 / n, w1 / n, w2 / n]


def turn_equity(hole, board4, opp_range, unseen, rng, max_pairs=0, rivers_per_pair=1):
    """
    Equity of two hole cards on the turn against a weighted opponent range.

    opp_range: list of (a, b, weight) built by build_opp_range.
    unseen:    cards that can still be the river (not ours, not on the board,
               not discarded).
    max_pairs: if > 0, a random subset of that many opponent hands is used.
    """
    h0, h1 = hole
    t = board4[3]
    k4 = RK[board4[0]] + RK[board4[1]] + RK[board4[2]] + RK[t]
    s4 = SK[board4[0]] + SK[board4[1]] + SK[board4[2]] + SK[t]
    rivers = [c for c in unseen if c != t]
    ctx = {}
    for r in rivers:
        kb = k4 + RK[r]
        fs = THREE_SUIT[s4 + SK[r]]
        mb = 0
        if fs >= 0:
            for x in (board4[0], board4[1], board4[2], t, r):
                if SUIT[x] == fs:
                    mb |= BIT[x]
        ctx[r] = (kb, fs, mb, _val2(kb, fs, mb, h0, h1))
    pairs = opp_range
    if max_pairs and len(pairs) > max_pairs:
        pairs = rng.sample(pairs, max_pairs)
    nr = len(rivers)
    rnd = rng.random
    nf = NF
    num = 0.0
    den = 0.0
    for a, b, w in pairs:
        if a == t or b == t:
            continue
        for _ in range(rivers_per_pair):
            r = rivers[int(rnd() * nr)]
            while r == a or r == b:
                r = rivers[int(rnd() * nr)]
            kb, fs, mb, mv = ctx[r]
            if fs >= 0:
                ov = _val2(kb, fs, mb, a, b)
            else:
                ov = nf[kb + RK[a] + RK[b]]
            den += w
            if mv > ov:
                num += w
            elif mv == ov:
                num += 0.5 * w
    return num / den if den > 0 else 0.5


def river_strength(hole, board5, opp_range):
    """Chance of winning the showdown (ties count half) against a weighted opponent range."""
    kb, fs, mb = _board_ctx(board5)
    mv = _val2(kb, fs, mb, hole[0], hole[1])
    t = board5[3]
    r = board5[4]
    nf = NF
    num = 0.0
    den = 0.0
    if fs >= 0:
        for a, b, w in opp_range:
            if a == t or b == t or a == r or b == r:
                continue
            ov = _val2(kb, fs, mb, a, b)
            den += w
            if mv > ov:
                num += w
            elif mv == ov:
                num += 0.5 * w
    else:
        for a, b, w in opp_range:
            if a == t or b == t or a == r or b == r:
                continue
            ov = nf[kb + RK[a] + RK[b]]
            den += w
            if mv > ov:
                num += w
            elif mv == ov:
                num += 0.5 * w
    return num / den if den > 0 else 0.5


def hand_percentile(hole, board5):
    """Share of all other two-card hands that this hand beats on a finished board."""
    dead = set(hole)
    dead.update(board5)
    unseen = [c for c in range(52) if c not in dead]
    pairs = []
    for i in range(len(unseen)):
        a = unseen[i]
        for j in range(i + 1, len(unseen)):
            pairs.append((a, unseen[j], 1.0))
    return river_strength(hole, board5, pairs)


def showdown_sign(hole_a, hole_b, board5):
    """+1 if hole_a wins, -1 if hole_b wins, 0 for a split pot."""
    kb, fs, mb = _board_ctx(board5)
    va = _val2(kb, fs, mb, hole_a[0], hole_a[1])
    vb = _val2(kb, fs, mb, hole_b[0], hole_b[1])
    return (va > vb) - (va < vb)


# ---------------------------------------------------- 3. discard reading

FD_BONUS = 786432          # flush draw: three quarters of a hand category
READ_LOW_WEIGHT = 0.2      # weight of holdings that do not fit the opponent's discard


def _build_sd_bonus():
    """Straight-draw bonus for a five-card rank mask: open-ended 0.5, gutshot 0.15 category."""
    table = [0] * 8192
    for m in range(8192):
        if STRAIGHT_HI[m]:
            continue
        outs = 0
        for r in range(13):
            if not m >> r & 1 and STRAIGHT_HI[m | 1 << r]:
                outs += 1
        if outs >= 2:
            table[m] = 524288
        elif outs == 1:
            table[m] = 157286
    return table


SD_BONUS = _build_sd_bonus()


def build_opp_range(my_hole3, flop, opp_discard):
    """
    Weighted list of the opponent's possible kept cards after the discard.

    A holding (a, b) fits the exposed discard d when keeping (a, b) on this
    flop looks at least as good as keeping (a, d) or (b, d): made hand value
    plus a bonus for flush and straight draws. Holdings that fit get weight
    1, the rest READ_LOW_WEIGHT, because opponents do not all discard well.

    Returns (range, unseen) where unseen is the list of cards we cannot see.
    """
    dead = set(my_hole3)
    dead.update(flop)
    if opp_discard is not None:
        dead.add(opp_discard)
    unseen = [c for c in range(52) if c not in dead]
    if opp_discard is None:
        rng_list = []
        for i in range(len(unseen)):
            a = unseen[i]
            for j in range(i + 1, len(unseen)):
                rng_list.append((a, unseen[j], 1.0))
        return rng_list, unseen

    f0, f1, f2 = flop
    kf = RK[f0] + RK[f1] + RK[f2]
    skf = SK[f0] + SK[f1] + SK[f2]
    mf = BIT[f0] | BIT[f1] | BIT[f2]
    nf = NF
    d = opp_discard
    kd = kf + RK[d]
    sd = skf + SK[d]
    md = mf | BIT[d]
    with_d = {}
    for a in unseen:
        sk = sd + SK[a]
        m = md | BIT[a]
        v = FLUSH_VAL[m] if FLUSH_SUIT[sk] >= 0 else nf[kd + RK[a]]
        if FOUR_FLUSH[sk]:
            v += FD_BONUS
        with_d[a] = v + SD_BONUS[m]
    low = READ_LOW_WEIGHT
    rng_list = []
    n = len(unseen)
    for i in range(n):
        a = unseen[i]
        ka = kf + RK[a]
        sa = skf + SK[a]
        ma = mf | BIT[a]
        da = with_d[a]
        for j in range(i + 1, n):
            b = unseen[j]
            sk = sa + SK[b]
            m = ma | BIT[b]
            v = FLUSH_VAL[m] if FLUSH_SUIT[sk] >= 0 else nf[ka + RK[b]]
            if FOUR_FLUSH[sk]:
                v += FD_BONUS
            v += SD_BONUS[m]
            rng_list.append((a, b, 1.0 if (v >= da and v >= with_d[b]) else low))
    return rng_list, unseen


# ------------------------------------------------- 4. betting abstraction

STACK = 200
MAX_RAISES = 4
POT_EDGES = (6, 10, 14, 20, 30, 46, 70, 110, 180)    # pot at the start of a street
ALLIN_FRAC = 0.67      # a bet or raise this large relative to the stack is treated as all-in
# Hand-strength buckets: bucket i holds the hands between quantile i-1 and i
# of the strength distribution on that street (finer at the top).
BUCKET_QUANTILES = (0.08, 0.16, 0.25, 0.34, 0.43, 0.52, 0.60, 0.68,
                    0.75, 0.81, 0.86, 0.90, 0.935, 0.96, 0.98)
NUM_BUCKETS = len(BUCKET_QUANTILES) + 1


def bucket_percentile(bucket):
    """Share of hands weaker than the middle of a bucket."""
    lo = BUCKET_QUANTILES[bucket - 1] if bucket > 0 else 0.0
    hi = BUCKET_QUANTILES[bucket] if bucket < len(BUCKET_QUANTILES) else 1.0
    return 0.5 * (lo + hi)


def pot_class(pot_start):
    return bisect_right(POT_EDGES, pot_start - 1)


def bucket_of(equity, edges):
    return bisect_right(edges, equity)


def abs_actions(P, S, b_me, b_opp, nraise):
    """
    Abstract actions at a postflop decision, as a string.

    P: pot at the start of the street. S: chips each player had behind at the
    start of the street. b_me, b_opp: chips put in on this street. nraise:
    bets and raises made on this street so far.

      x check   h bet half pot   p bet pot   a all-in
      f fold    c call           r pot-sized raise
    """
    to_call = b_opp - b_me
    cur = P + b_me + b_opp
    if to_call <= 0:
        if nraise >= MAX_RAISES or S <= 0:
            return "x"
        acts = "x"
        limit = S * ALLIN_FRAC
        half = max(2, (cur + 1) // 2)
        if half < limit:
            acts += "h"
            if half < cur < limit:
                acts += "p"
        return acts + "a"
    if b_opp >= S or nraise >= MAX_RAISES:
        return "fc"
    if b_opp + cur + to_call < S * ALLIN_FRAC:
        return "fcra"
    return "fca"


def abs_amount(action, P, S, b_me, b_opp):
    """Raise-to amount (chips on this street) of an abstract bet or raise."""
    cur = P + b_me + b_opp
    if action == "h":
        return max(2, (cur + 1) // 2)
    if action == "p":
        return cur
    if action == "r":
        return b_opp + cur + (b_opp - b_me)
    return S


def classify_raise(amount, P, S, b_actor, b_other):
    """Map a real bet or raise (to `amount`) by a player onto an abstract action letter."""
    if amount >= S * ALLIN_FRAC:
        return "a"
    if b_other == 0 and b_actor == 0:           # opening bet
        frac = amount / float(P) if P > 0 else 9.9
        if frac <= 0.75:
            return "h"
        if frac <= 2.0:
            return "p"
        return "a"
    return "r"


def node_key(pc, agg, hist, acts):
    """Key of a decision node inside a street table. agg: 0 none, 1 me, 2 opponent."""
    return "%d%d:%s:%s" % (pc, agg, hist, acts)


# ----------------------------------------------------- 5. preflop strength

def combo_class(a, b):
    """Index 0..168 of a two-card starting hand: pairs, suited, offsuit."""
    ra, rb = RANK[a], RANK[b]
    if ra < rb:
        ra, rb = rb, ra
    if ra == rb:
        return ra
    tri = ra * (ra - 1) // 2 + rb              # 0..77 for ra > rb
    return 13 + tri + (78 if SUIT[a] != SUIT[b] else 0)


def combo_strengths(hole3, e2):
    """Equities of the three two-card combinations of a three-card hand, best first."""
    a, b, c = hole3
    s = [e2[combo_class(a, b)], e2[combo_class(a, c)], e2[combo_class(b, c)]]
    s.sort(reverse=True)
    return s


def preflop_strength(hole3, e2, weights):
    """
    Strength of three hole cards before the flop.

    The three two-card combinations are ranked by their heads-up equity and
    combined with fitted weights (intercept, best, middle, worst) so that the
    result estimates the hand's all-in equity in Discard Hold'em.
    """
    s = combo_strengths(hole3, e2)
    return weights[0] + weights[1] * s[0] + weights[2] * s[1] + weights[3] * s[2]


def percentile(strength, quantiles):
    """Fraction of starting hands that are weaker, from a sorted quantile table."""
    return bisect_right(quantiles, strength) / float(len(quantiles))


# ------------------------------------------------ 6. preflop abstraction

# Strength buckets by percentile of the three-card hand (finer at the top).
PREFLOP_EDGES = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60,
                 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.94, 0.97, 0.99)
NUM_PREFLOP_BUCKETS = len(PREFLOP_EDGES) + 1
PREFLOP_OPEN = 6           # the button's raise
PREFLOP_ISO = 8            # the big blind's raise over a limp
PREFLOP_RERAISE = (3.3, 2.5)   # size of the first and second re-raise, times the raise faced
PREFLOP_MAX_RAISES = 3     # voluntary raises; the big blind is the first of the four allowed


def preflop_bucket(pct):
    return bisect_right(PREFLOP_EDGES, pct)


def preflop_actor(hist):
    """Who acts after the preflop actions in hist: 1 the button, 0 the big blind."""
    return 1 if len(hist) % 2 == 0 else 0


def preflop_bets(hist):
    """[big blind's chips, button's chips] after the preflop actions in hist."""
    bets = [2, 1]
    actor = 1
    raises = 0
    for a in hist:
        if a == "c":
            bets[actor] = bets[1 - actor]
        elif a == "a":
            bets[actor] = STACK
            raises += 1
        elif a == "r":
            faced = bets[1 - actor]
            if raises == 0:
                bets[actor] = PREFLOP_ISO if hist[0] == "c" else PREFLOP_OPEN
            else:
                bets[actor] = int(round(PREFLOP_RERAISE[min(raises, 2) - 1] * faced))
            raises += 1
        actor = 1 - actor
    return bets


def preflop_last_raiser(hist):
    last = -1
    actor = 1
    for a in hist:
        if a in "ra":
            last = actor
        actor = 1 - actor
    return last


def preflop_actions(hist):
    """Abstract actions available after hist: f fold, c call or limp, x check,
    r raise, a all-in."""
    raises = sum(1 for a in hist if a in "ra")
    if hist == "":
        return "fcra"
    if hist == "c":
        return "xra"
    if hist.endswith("a"):
        return "fc"
    if raises >= PREFLOP_MAX_RAISES:
        return "fc"
    if raises == PREFLOP_MAX_RAISES - 1:
        nxt = int(round(PREFLOP_RERAISE[1] * max(preflop_bets(hist))))
        if nxt >= ALLIN_FRAC * STACK:
            return "fca"
    return "fcra"


# ------------------------------------------- 7. draw-aware strength buckets

# Flop and turn buckets split hands into made hands and strong draws, keeping 16 rows:
# 12 buckets of made hands and 4 of draws, each by equity quantile within its group.
# Draws are only 11% (flop) to 17% (turn) of hands, so they get fewer, wider buckets.
MADE_QUANTILES = (0.08, 0.17, 0.26, 0.35, 0.44, 0.53, 0.62, 0.71, 0.79, 0.87, 0.94)
DRAW_QUANTILES = (0.25, 0.50, 0.75)
NUM_MADE = len(MADE_QUANTILES) + 1


def draw_flag(hole, board):
    """True for a flush draw or an open-ended (or double gutshot) straight draw that uses
    at least one hole card, on a flop or turn, when the hand is not already a flush or
    a straight."""
    cards = list(hole) + list(board)
    flush_draw = False
    for s in range(4):
        n = 0
        for c in cards:
            if SUIT[c] == s:
                n += 1
        if n >= 5:
            return False
        if n == 4 and (SUIT[hole[0]] == s or SUIT[hole[1]] == s):
            flush_draw = True
    m = 0
    mb = 0
    for c in cards:
        m |= BIT[c]
    for c in board:
        mb |= BIT[c]
    if STRAIGHT_HI[m]:
        return False
    if flush_draw:
        return True
    outs = 0
    for r in range(13):
        bit = 1 << r
        if not m & bit and STRAIGHT_HI[m | bit] and not STRAIGHT_HI[mb | bit]:
            outs += 1
    return outs >= 2


def bucket2(equity, draw, edges_made, edges_draw):
    """Bucket 0..11 for made hands, 12..15 for draws."""
    if draw:
        return NUM_MADE + bisect_right(edges_draw, equity)
    return bisect_right(edges_made, equity)
