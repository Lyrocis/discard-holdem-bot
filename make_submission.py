"""
Packs mccfr_bot/ into submission.zip with bot.py at the top level and checks
the 5 MB limits (the zip itself, and the JSON tables on their own).

    python3 make_submission.py
"""

import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "mccfr_bot")
OUT = os.path.join(ROOT, "submission.zip")
LIMIT = 5 * 1000 * 1000
FILES = ("bot.py", "pokerlib.py", "opponent.py", "riversolve.py",
         "tables/preflop.json",
         "tables/preflop_strategy.json", "tables/flop.json",
         "tables/turn.json", "tables/river.json")


def main():
    missing = [f for f in FILES if not os.path.isfile(os.path.join(SRC, f))]
    if missing:
        sys.exit("missing files: %s" % ", ".join(missing))
    tables = sum(os.path.getsize(os.path.join(SRC, f)) for f in FILES if f.endswith(".json"))
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in FILES:
            z.write(os.path.join(SRC, f), f)
    size = os.path.getsize(OUT)
    print("tables (uncompressed JSON): %.2f MB" % (tables / 1e6))
    print("submission.zip:             %.2f MB  (%d files, bot.py at top level)"
          % (size / 1e6, len(FILES)))
    if tables > LIMIT or size > LIMIT:
        sys.exit("over the 5 MB limit")
    print("OK: within the 5 MB limit")


if __name__ == "__main__":
    main()
