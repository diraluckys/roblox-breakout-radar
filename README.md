# Undervisited Radar — Roblox Breakout Forecaster

[![make.fun](https://img.shields.io/badge/make.fun-bounty-ff5da2)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An entry for make.fun's **“Undervisited Radar: Rank the Next Roblox
Breakout”** bounty ($500 in USDC). It reads one snapshot of Roblox game
records and writes a ranked shortlist of the games under 25,000 visits
most likely to pass 100,000 visits within the following 30 days.

## How it works

Every eligible game is scored by a small logistic model whose weights were
fitted on the 12 public practice snapshots the bounty kit ships, with
their known 30-day outcomes. The model looks for **sustained, smooth
growth rather than a single spike**:

- **Slope on nonzero days** — steady growers keep rising day after day;
  one-day spikes and fading launches do not.
- **Biggest single-day jump** — a game whose visits jump 20–40x in one
  day is a spike that fades within days; real breakouts never jump more
  than about 2x in a day. This is the model's strongest negative signal.
- **30-day projection** — the recent daily level grown at the fitted
  slope, added to the visits the game already has. A game must plausibly
  reach 100,000 visits.
- **Required growth multiple** — how many times the recent daily level
  must grow, on average, to reach 100,000 visits in 30 days. The smaller
  the gap, the likelier the breakout.
- **Favorites share and session length** — staying power shows, noisily,
  in these two numbers.
- **Platform drift** — the median late-half / early-half daily visits of
  the established games (≥25,000 visits) tells the program what kind of
  week this is: viral (drift ≥ 1.15, 11–18 breakouts), normal
  (0.99–1.15, 4–8), quiet (0.90–0.99, 2–4), or a week where nothing
  breaks out (drift ≤ 0.90). The shortlist length follows the week kind
  (viral 10, normal 5, quiet 3, none 0), and on a no-breakout week the
  program outputs an empty list — the only answer that scores there.

## Results on the public examples

Scored with the kit's own checker on all 13 public examples
(12 practice snapshots + the brief's example):

| Case | Week kind | Score | Bar | Result |
| --- | --- | --- | --- | --- |
| ex1 | example | 1.000 | 1.0 | pass |
| p01 | quiet | 0.000 | 0.4 | fail |
| p02 | quiet | 0.704 | 0.4 | pass |
| p03 | quiet | 0.765 | 0.4 | pass |
| p04 | normal | 0.470 | 0.4 | pass |
| p05 | normal | 0.723 | 0.4 | pass |
| p06 | normal | 0.555 | 0.4 | pass |
| p07 | viral | 0.635 | 0.4 | pass |
| p08 | viral | 0.870 | 0.4 | pass |
| p09 | viral | 0.628 | 0.4 | pass |
| p10 | none | 1.000 | 0.4 | pass |
| p11 | none | 1.000 | 0.4 | pass |
| p12 | none | 1.000 | 0.4 | pass |

**92 / 100 dev points (12 of 13 cases pass).** Leave-one-case-out
validation passes 11 of the 12 practice snapshots; the one miss (p01)
is a quiet week whose two breakouts sit behind two near-misses (final
visits 86,750 and 80,993 against the 100,000 bar) that no signal in the
snapshot separates from them.

## Running it

The grader mounts one snapshot at `/input/<id>.in`; the program writes
`{"ranked": [...]}` to `/output/<id>.out`:

```sh
python3 main.py
```

For local testing, point it at directories instead:

```sh
INPUT_DIR=examples/input OUTPUT_DIR=examples/output python3 main.py
```

Or pipe a single snapshot through stdin (the answer goes to stdout):

```sh
python3 main.py < snapshot.json
```

A single input path may also be given as the first argument, with an
optional output path as the second. The program is deterministic (ties
break by game id), uses only the Python standard library, makes no
network calls and reads nothing outside the snapshot it is handed. It
runs each case in about 50 ms, far inside the 2-second cap.

## License

MIT — see [LICENSE](LICENSE).
