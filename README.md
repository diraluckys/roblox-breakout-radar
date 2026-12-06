# Undervisited Radar: Rank the Next Roblox Breakout

Entry for the make.fun competition `u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`.
Reads one snapshot from `/input/<id>.in`, writes the ranked picks to
`/output/<id>.out` (`{"ranked": [...]}`).

## Approach

The program projects each eligible game (visits < 25,000) 30 days forward and
ranks by projected visits, keeping only games that project above a threshold —
and returning an empty list when nothing does (the correct answer for
no-breakout weeks).

1. **De-spike.** A day more than 3x the median of the previous 3 nonzero days
   starts a spike; the spike day and its decaying tail are dropped before any
   fitting. One-day spikes that fade are the classic trap in this data.
2. **Robust trend.** A Theil–Sen fit (median pairwise slope) on log daily
   visits gives each game's current daily rate (fitted level at the last day)
   and growth rate, immune to the remaining noise.
3. **Shrink to the platform.** Each slope is shrunk toward the week's
   platform drift (median trend across all games): viral weeks drift up,
   quiet weeks drift down, no-breakout weeks down hardest. Young games shrink
   most, since a launch ramp is not sustained growth.
4. **Staying power.** Favorites share and session length decide how much of
   the observed growth survives: fitted persistence is ~10% for low-quality
   games and up to 65% for high-quality ones. The same signals scale the
   projected total.
5. **Threshold.** Picks must project above 100,000 visits (120,000 when the
   platform drifts down hard), so weak weeks yield an empty list.

Calibrated on the kit's 12 practice snapshots; deterministic, stdlib-only
Python, no network, runs in well under the 2-second cap.

## Run

```sh
python3 main.py            # reads /input/*.in, writes /output/*.out
python3 main.py in.json out.json   # explicit paths (testing)
```
