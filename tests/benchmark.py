"""
Plays one bot against one or more opponents over several matches and prints a
one-line summary per opponent. Matches run four at a time with fixed seeds, so
two versions of the bot can be compared on the same deals.

    python3.11 tests/benchmark.py BOT --opponents OPP [OPP ...] [--matches 16] [--stage 1]
    python3.11 tests/benchmark.py mccfr_bot/bot.py --opponents tests/opponents/*.py
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.path.join(ROOT, "Starter_Kit", "engine.py")


def one(args):
    bot, opp, seed, stage, logdir = args
    d = os.path.join(logdir, "s%d" % seed)
    os.makedirs(d, exist_ok=True)
    out = subprocess.run([sys.executable, ENGINE, bot, opp, "--seed", str(seed),
                          "--stage", str(stage), "--log-dir", d],
                         capture_output=True, text=True).stdout
    m = re.search(r"A\s+\S+\s+net\s+([+-]?\d+)\s+time used\s+([\d.]+) s.*notices (\d+)", out)
    return int(m.group(1)), float(m.group(2)), int(m.group(3)), "forfeit" in out


def main():
    if not os.path.isfile(ENGINE):
        sys.exit("Starter_Kit/engine.py not found: put the organisers' starter kit in Starter_Kit/")
    ap = argparse.ArgumentParser()
    ap.add_argument("bot")
    ap.add_argument("--opponents", nargs="+", required=True)
    ap.add_argument("--matches", type=int, default=16)
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--seed-base", type=int, default=100, help="first deal seed")
    ap.add_argument("--log-dir", default=None, help="keep match logs here (default: temporary)")
    args = ap.parse_args()
    hands = 400 if args.stage == 1 else 1000
    base = args.log_dir or tempfile.mkdtemp(prefix="bench_")
    for opp in args.opponents:
        name = os.path.splitext(os.path.basename(opp))[0]
        if name in ("bot", "poker_bot"):
            name = os.path.basename(os.path.dirname(os.path.abspath(opp)))
        logdir = os.path.join(base, name)
        jobs = [(args.bot, opp, args.seed_base + i, args.stage, logdir)
                for i in range(args.matches)]
        with ThreadPoolExecutor(4) as ex:
            res = list(ex.map(one, jobs))
        nets = [r[0] for r in res]
        mean = sum(nets) / float(len(nets))
        sd = (sum((x - mean) ** 2 for x in nets) / max(1, len(nets) - 1)) ** 0.5
        se = sd / len(nets) ** 0.5 / hands
        print("%-18s won %2d of %2d | %+.2f chips/hand (+-%.2f) | max time %.1fs | notices %d | forfeits %d"
              % (name, sum(1 for x in nets if x > 0), len(nets), mean / hands, se,
                 max(r[1] for r in res), sum(r[2] for r in res), sum(r[3] for r in res)), flush=True)


if __name__ == "__main__":
    main()
