"""
riversolve.py - real-time solver for the river betting round.

The trained tables see the river through 16 strength buckets, a pot class and
two bet sizes. Once the river card is out there is nothing left to deal, so the
last betting round can be solved exactly for the hand being played: with the
real pot and stacks, the opponent's real bet size, and both players' ranges
split into many more strength classes. This is where the time bank is spent.

The solver runs CFR+ in vector form. Each player's range is a list of weights
over K strength classes (class 0 weakest); a higher class beats a lower one
and equal classes split the pot. Card removal between the two ranges is
ignored, which is what makes one iteration cost only a few thousand list
operations.

Players: 0 is the big blind (acts first), 1 is the button.
"""

import time

ALLIN_NEAR = 0.70          # a bet or raise this close to the stack becomes all-in
OPEN_FRACTIONS = (0.40, 0.90)
MAX_RAISES = 3             # bet, raise, re-raise; then only call or fold


class Node(object):
    __slots__ = ("player", "acts", "amounts", "kids", "reg", "ssum", "actual")

    def __init__(self, player):
        self.player = player
        self.acts = []        # letters: x check, b bet, r raise, a all-in, f fold, c call
        self.amounts = []     # raise-to amount on this street (0 for x, f, c)
        self.kids = []        # Node, or ('F', folder, chips the folder loses) / ('S', chips each)
        self.reg = None
        self.ssum = None
        self.actual = -1      # index of the action that was really taken, if known


def build_tree(P, S, actual):
    """Betting tree for a river with pot P and S chips behind each player.

    actual: what has already happened on the river, as a list of ('x',) and
    ('b', amount) entries in order. Along that path the bet nearest in size is
    replaced by the real amount, so the solve is for the bet actually faced.
    Returns (root, node where the next decision is made) - the second is None if
    the path left the tree."""
    half = P // 2

    def mk(player, bets, nraise, path):
        node = Node(player)
        opp = 1 - player
        to_call = bets[opp] - bets[player]
        cur = P + bets[0] + bets[1]
        options = []
        if to_call > 0:
            options.append(("f", 0))
            options.append(("c", 0))
            if nraise < MAX_RAISES and bets[opp] < S:
                r = bets[opp] + cur + to_call
                if r < ALLIN_NEAR * S:
                    options.append(("r", r))
                options.append(("a", S))
        else:
            options.append(("x", 0))
            if S > 0:
                last = 0
                for frac in OPEN_FRACTIONS:
                    amt = max(2, int(round(frac * cur)))
                    if last < amt < ALLIN_NEAR * S:
                        options.append(("b", amt))
                        last = amt
                if S <= 2.5 * cur or last == 0:
                    options.append(("a", S))
        want = path[0] if path else None
        chosen = -1
        if want is not None:
            if want[0] == "x":
                chosen = 0 if to_call <= 0 else -2
            else:
                amt = min(want[1], S)
                cands = [i for i, o in enumerate(options) if o[0] in "bra"]
                if not cands or amt <= bets[opp]:
                    chosen = -2
                else:
                    best = min(cands, key=lambda i: abs(options[i][1] - amt))
                    letter = "a" if amt >= S else ("r" if to_call > 0 else "b")
                    options[best] = (letter, amt)
                    options = [o for j, o in enumerate(options)
                               if j == best or o[0] not in "bra" or o[1] != amt]
                    chosen = options.index((letter, amt))
        node.actual = chosen
        for i, (letter, amt) in enumerate(options):
            node.acts.append(letter)
            node.amounts.append(amt)
            rest = path[1:] if (i == chosen and path) else None
            if letter == "f":
                kid = ("F", player, half + bets[player])
            elif letter == "c":
                kid = ("S", half + bets[opp])
            elif letter == "x":
                if player == 0:
                    kid = mk(1, bets, nraise, rest)
                else:
                    kid = ("S", half)
            else:
                nb = list(bets)
                nb[player] = amt
                kid = mk(opp, nb, nraise + 1, rest)
            node.kids.append(kid)
        return node

    root = mk(0, (0, 0), 0, list(actual))
    node = root
    for _ in actual:
        if node.__class__ is not Node or node.actual < 0:
            return root, None
        node = node.kids[node.actual]
    if node.__class__ is not Node:
        return root, None
    return root, node


def _walk(node, r0, r1, weight, K):
    """One CFR+ pass. r0, r1: reach weights per class. Returns (values of player 0,
    values of player 1) per class, each already weighted by the opponent's reach."""
    if node.__class__ is not Node:
        if node[0] == "F":
            lose = node[2]
            t0 = sum(r0)
            t1 = sum(r1)
            if node[1] == 0:
                return [-lose * t1] * K, [lose * t0] * K
            return [lose * t1] * K, [-lose * t0] * K
        m = node[1]
        v0 = [0.0] * K
        v1 = [0.0] * K
        below0 = below1 = 0.0
        above0 = sum(r0)
        above1 = sum(r1)
        for k in range(K):
            a = r0[k]
            b = r1[k]
            above0 -= a
            above1 -= b
            v0[k] = m * (below1 - above1)
            v1[k] = m * (below0 - above0)
            below0 += a
            below1 += b
        return v0, v1

    n = len(node.acts)
    reg = node.reg
    if reg is None:
        reg = node.reg = [[0.0] * n for _ in range(K)]
        node.ssum = [[0.0] * n for _ in range(K)]
    ssum = node.ssum
    player = node.player
    mine = r0 if player == 0 else r1
    strat = []
    for k in range(K):
        row = reg[k]
        tot = 0.0
        for x in row:
            tot += x
        if tot > 0:
            strat.append([x / tot for x in row])
        else:
            strat.append([1.0 / n] * n)
    own = [0.0] * K
    other = [0.0] * K
    results = []
    for i in range(n):
        sub = [mine[k] * strat[k][i] for k in range(K)]
        if player == 0:
            v0, v1 = _walk(node.kids[i], sub, r1, weight, K)
            mv, ov = v0, v1
        else:
            v0, v1 = _walk(node.kids[i], r0, sub, weight, K)
            mv, ov = v1, v0
        results.append(mv)
        for k in range(K):
            own[k] += strat[k][i] * mv[k]
            other[k] += ov[k]
    for k in range(K):
        row = reg[k]
        srow = ssum[k]
        st = strat[k]
        base = own[k]
        w = weight * mine[k]
        for i in range(n):
            x = row[i] + results[i][k] - base
            row[i] = x if x > 0 else 0.0
            srow[i] += w * st[i]
    if player == 0:
        return own, other
    return other, own


def solve(root, r0, r1, budget_s, min_iters=60, max_iters=150):
    """Run CFR+ until the time budget is used. Returns the number of iterations.
    Iteration t is weighted t squared in the average, so the near-random early
    iterations leave almost no trace in the final strategy."""
    K = len(r0)
    start = time.perf_counter()
    it = 0
    while it < max_iters:
        it += 1
        _walk(root, r0, r1, it * it, K)
        if it >= min_iters and time.perf_counter() - start >= budget_s:
            break
    return it


def strategy(node, k):
    """Average strategy of the player to act at node, for strength class k."""
    row = node.ssum[k] if node.ssum is not None else None
    if row is None or sum(row) <= 0:
        return None
    tot = sum(row)
    return [x / tot for x in row]


def make_classes(mine, theirs, K):
    """Turn two weighted lists of (showdown value, weight) into class vectors.

    Classes are cut at equal shares of the combined weight, never between equal
    values. Returns (my vector, their vector, function value -> class index)."""
    tm = sum(w for _, w in mine) or 1.0
    tt = sum(w for _, w in theirs) or 1.0
    merged = {}
    for v, w in mine:
        e = merged.setdefault(v, [0.0, 0.0])
        e[0] += w / tm
    for v, w in theirs:
        e = merged.setdefault(v, [0.0, 0.0])
        e[1] += w / tt
    values = sorted(merged)
    mv = [0.0] * K
    tv = [0.0] * K
    cuts = []                     # highest value of each class
    acc = 0.0
    k = 0
    for v in values:
        a, b = merged[v]
        mv[k] += a
        tv[k] += b
        acc += a + b
        if acc >= 2.0 * (k + 1) / K and k < K - 1:
            cuts.append(v)
            k += 1
    used = k + 1
    mv, tv = mv[:used], tv[:used]

    def class_of(value):
        lo, hi = 0, len(cuts)
        while lo < hi:
            mid = (lo + hi) // 2
            if cuts[mid] < value:
                lo = mid + 1
            else:
                hi = mid
        return min(lo, used - 1)

    return mv, tv, class_of
