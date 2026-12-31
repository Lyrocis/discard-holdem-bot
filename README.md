# Discard Hold'em MCCFR bot

A heads-up no-limit poker bot for **Discard Hold'em**, built for a two-person team Pokerbots
competition (November 2026). Strategy tables are trained with Monte Carlo counterfactual regret
minimisation (MCCFR), then combined in play with equity-based rules, discard reading and
opponent modelling. Standard-library Python only; runs on Python 3.9 and later (the
tournament used 3.11).

**Result:** qualified for the 32-team finals, out of 61 teams.

Made by [Lyrocis](https://github.com/Lyrocis) and [Naman Sachdeva](https://github.com/CantWinthis), with help from AI coding assistants. The game, the rules and the match
engine are the organisers' work; the engine is not included here.

## The game

Discard Hold'em is heads-up no-limit Texas Hold'em with two changes:

- **Three hole cards.** Each player is dealt three hole cards.
- **Simultaneous exposed discard.** After the flop betting, both players discard one hole card
  at the same time. Both discards are shown to both players, and the hand continues with two
  hole cards each.

Blinds 1/2, stacks of 200 reset every hand, at most four bets or raises per street. Matches
are played as *duplicate deals*: every deal is played twice, in two legs run by fresh bot
processes, with the hole cards and seats swapped in the second leg, so card luck largely
cancels out. Bots talk to the match engine through JSON lines on stdin/stdout, under a time
bank of 30 s per 200-hand leg (75 s per 500-hand leg), 1 vCPU and 1 GB of memory.

## Layout

| Path | What it is |
|---|---|
| `mccfr_bot/bot.py` | The bot. Reads the protocol on stdin, replies on stdout. |
| `mccfr_bot/pokerlib.py` | Shared core: `eval5` / `eval7` hand evaluators, equity, discard reading, betting abstraction. |
| `mccfr_bot/opponent.py` | Opponent model: frequencies of the opponent's play within a leg and the adjustments derived from them. |
| `mccfr_bot/riversolve.py` | Real-time river solver (built and tested, switched off; see below). |
| `mccfr_bot/tables/` | Trained tables: preflop equities and strategy, and MCCFR strategies for the flop, turn and river. |
| `training/` | Scripts that build the preflop tables and train the MCCFR tables. |
| `tests/test_bot.py` | Lock, discard and legality checks; 3,000 random requests must all get legal replies. |
| `tests/test_eval.py` | Checks the hand evaluators against the organisers' engine and times them. |
| `tests/benchmark.py` | Plays a bot against a list of opponents on fixed seeds and prints wins and chips per hand. |
| `tests/opponents/` | Simple sparring bots with different styles, and `mirror_*.py`: the bot's own strategy with unusual bet sizes, to test how it handles sizes its tables do not know. |
| `make_submission.py` | Packs `submission.zip` (bot.py at the top level) and checks the 5 MB limit. |

The organisers' starter kit (match engine and rules) is not included. To run local matches,
`tests/test_eval.py` or `tests/benchmark.py`, put it in `Starter_Kit/` so that
`Starter_Kit/engine.py` exists.

## Commands

Run the bot tests:

    python3 tests/test_bot.py
    python3 tests/test_eval.py          # needs Starter_Kit/engine.py

Play a local match, or a benchmark on fixed seeds:

    python3 Starter_Kit/engine.py mccfr_bot/bot.py tests/opponents/aggressive.py
    python3 tests/benchmark.py mccfr_bot/bot.py --opponents tests/opponents/*.py --matches 16

Retrain (about 5 hours on 8 cores: 52 minutes for the pool, 1 hour 50 for 15,000 MCCFR
iterations, 40 minutes for the preflop pool and strategy):

    python3 training/train_preflop.py
    python3 training/train_mccfr.py pool
    python3 training/train_mccfr.py train --rounds 15000
    python3 training/train_mccfr.py export
    python3 training/train_preflop_cfr.py pool
    python3 training/train_preflop_cfr.py train

Work files go to `training/work_precise/`. `train --resume --rounds N` runs N more iterations
from its checkpoint. The environment variables `BOT_DIR` and `WORK_DIR` train another bot
folder into another work folder, so experiments never touch the shipped tables, and
`FLOP_SAMPLES` / `TURN_RIVERS` set the equity accuracy. Those two must match `FLOP_SAMPLES`
and `TURN_RIVERS` in `bot.py`, or a strength bucket means something different in training and
in play. The shipped tables use 5,000 flop samples and 4 rivers per holding on the turn,
15,000 iterations of 24,000 deals each, on a pool of 800,000 deals.

Build the upload:

    python3 make_submission.py

## How the bot plays

**Preflop.** The three two-card combinations of the hole cards are ranked by their
heads-up equity and combined with fitted weights into one strength, which is turned into a
percentile over all 22,100 starting hands. The first action (fold, limp, raise) comes from an
MCCFR table, `preflop_strategy.json`. Whenever the bot faces a raise, equity rules decide: it
estimates the raiser's range from the raise count and size and calls when its equity against
that range beats the pot odds. The rules scored the same as the table in testing and fold
about half as often. Out of position a call assumes only 79% of raw equity is realised;
facing a re-raise, 88%, and the assumed re-raising range follows how often this opponent
really re-raises.

**Flop, turn, river (MCCFR).** A table node is identified by the pot class at the start of
the street, who bet last on the previous street, the actions so far on this street and the
actions available. Each node holds one strategy row per hand-strength bucket (16 buckets).
On the flop and turn the buckets separate made hands (12 buckets by equity) from strong draws
(4 buckets): flush draws and open-ended straight draws that use a hole card, so a draw and a
made hand with the same equity get different strategies. The river has 16 plain strength
buckets. Flop equity is estimated from 5,000 simulated deals: with 300, about 30% of hands
landed in the wrong bucket. Bets are abstracted to half pot, pot and all-in; raises to a
pot-sized raise and all-in.

**Discard.** The bot keeps the two cards with the best simulated equity. After the discards
are shown, it weights the opponent's possible holdings by whether throwing that card away
makes sense on the flop, and measures turn and river strength against that weighted range.

**Anti-fold rules.** The tables only know half-pot, pot-sized and all-in bets. When the
opponent bets less than the size it was mapped to, a table fold is kept only in proportion
to the bet's real size, and never when the pot odds are right. Where a table row was
visited too rarely in training to be trusted, the bot uses a minimum-defence rule: fold
only the weakest share of hands that the bet size justifies.

**Turn all-in calls.** On the turn, a call that would leave 50 chips or less behind, at pot
odds of 25% or more, is made only with equity of at least 0.90 (`TURN_SHOVE_CALL_EQ`);
otherwise the bot folds. Equity is measured against the discard-weighted range, but bets
that size come from much stronger ranges (see *Lessons* below).

**Opponent adaptation.** After every hand the bot updates how often the opponent bets and
folds after the flop, how strong the hands are that they show down after betting, and how
often they raise, re-raise or go all-in before the flop. Each number starts from a neutral
prior, so nothing changes until there is evidence. Then, in bounded steps: it calls lighter
against opponents who bet too often or show down weak hands, folds more against those who
only bet strong hands, stops bluffing and value-bets thinner against those who never fold,
and widens its calling range against frequent all-ins. When the hands an opponent shows
after betting the river are clearly stronger than balanced, it folds its weakest calls to
river bets of a third of the pot or more. Against a balanced opponent all adjustments stay
at zero.

**River solver (off).** `mccfr_bot/riversolve.py` re-solves the river betting round in real
time with the actual pot, stacks and bet sizes, starting from the ranges in `river.json`, in
about 45 ms per decision. It is switched off (`RIVER_SOLVER` in `bot.py`): it was level with
the table strategy on river hands and clearly worse against one sparring bot (25 of 48
matches won with it on, 31 to 34 with it off).

**Lock (off).** The bot can stop playing once its winnings in a leg, minus the blinds to
fold out the remaining hands, reach twice the tie-break cap. It is switched off
(`LOCK_ENABLED` in `bot.py`): in replays of logged matches it never won a match and cost one
or two in 48, because the other leg replays the same deals with the cards swapped.

## Test results

The bot was tested against three bots written by other people (called sparring bots A, B
and C here) and against the style bots in `tests/opponents/`. All comparisons are paired:
both versions play the same seeds, two legs per match.

Before the final change, against the previous build:

| Opponent | Matches | Shipped build | Build before it |
|---|---|---|---|
| Sparring bot A | 200 | 142 won, +0.73 chips/hand | 142 won, +0.72 |
| Sparring bot B | 200 | 152 won, +0.76 | 153 won, +0.67 |
| Head-to-head, shipped vs before | 100 | 57 won, +0.20 | |

The final change (turn all-in calls), 48 matches of 1,000 hands per opponent:

| Opponent | Before | After | Difference |
|---|---|---|---|
| Sparring bot C | 28 won, +0.25 chips/hand | 40 won, +0.79 | +0.54 ± 0.11 |
| Sparring bot A | 40 won, +0.68 | 38 won, +0.63 | -0.05 ± 0.13 (noise) |
| Sparring bot B | 45 won, +0.73 | 38 won, +0.68 | -0.05 ± 0.13 (noise) |

Unusual bet sizes do not exploit it. Against its own strategy betting other sizes after the
flop (100 matches each): quarter-pot bets -0.07 chips/hand, random sizes from 0.2 to 1.5 pots
-0.03, 1.6-pot overbets +0.49, unchanged control -0.01. The uncertainty is about ±0.1, so
only the overbets make a difference, and they cost the bettor.

In full matches the bot used about 6 s of its 75 s time bank per 500-hand leg, its slowest
reply took 23 ms, and it peaked at 38 MB of memory.

## What was tried and left out

Each of these is in the code but inactive, with the measured reason (48 matches against
sparring bot A unless noted):

| Idea | Result |
|---|---|
| Real-time river solver (`RIVER_SOLVER`) | 25 wins with it, 31 to 34 without |
| Extra bluffing and bet sizing against over-folders (`EXPLOIT_STRENGTH`) | 25 wins, +0.07 chips/hand; the opponent adapted |
| Finer tables: third-pot bet, 24 buckets | 32 wins, +0.49; the tables of the time 31 wins, +0.64 |
| MCCFR preflop when facing a raise | same result, twice the folding |
| Folding weak flop calls against turn barrelers (`FLOP_BARREL_AWARE`) | level against A, worse against B |
| Exploitation at quarter strength (`EXPLOIT_STRENGTH = 0.25`) | level with the shipped build within the noise |
| Long training alone, 300-sample equities | level against A; head-to-head +0.10, within the noise |
| Accurate equities in play with tables trained on noisy ones | 130 wins of 200, down from 142 |

## Lessons

- **Measure before shipping, on paired seeds.** Single 1,000-hand matches swing by about ±750
  chips even between a stronger and a weaker bot, so one match says little. Every change was
  judged on 48 or more paired matches, and differences under about 0.2 chips/hand were
  treated as noise.
- **Separate luck from leaks.** Scoring every all-in by its equity at the moment the chips
  went in showed that the bot was not unlucky in its losing matches. It was calling turn
  all-ins as an underdog: across 40 matches against sparring bot C it called 172 of them and
  won 27%, about -400 chips per match. Its equity was measured against the opponent's whole
  discard-weighted range, but a turn shove comes from a much stronger range. Folding below
  0.90 equity fixed it, and those calls turned out to lose against the other sparring bots too.
- **Opponents adapt.** Heavier exploitation (extra bluffs against a bot that folded too much)
  backfired against an adaptive opponent, which started calling the extra bets.
