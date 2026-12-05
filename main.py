#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot of Roblox game records and writes a ranked shortlist of
the game ids most likely to pass 100,000 visits within the 30 days after
the snapshot. Only games under 25,000 total visits may be picked.

How it works
------------
The snapshot is a JSON object {"snapshot_date": ..., "games": [...]} where
each game carries id, name, creator, total visits, favorites, average
session length, days since release and 14 daily visit counts.

The program scores every eligible game with a small logistic model whose
weights were fitted on the 12 public practice snapshots the bounty kit
ships (with their known 30-day outcomes). The model looks for sustained,
smooth growth rather than a single spike:

* slope_nz / slope14: the log-linear growth rate of daily visits, fitted
  on the days with visits and on the whole window. Steady growers keep
  rising; one-day spikes and fading launches do not.
* max_jump: the biggest single-day jump (excluding jumps from zero, which
  are just a new launch's first day). A game whose visits jump 20-40x in
  one day is a spike that fades within days; real breakouts never jump
  more than about 2x in a day.
* log_proj: a conservative 30-day projection -- the recent daily level
  grown at the fitted slope, capped -- added to the visits the game
  already has. A game must plausibly reach 100,000 visits.
* gap_ratio: how many times the recent daily level must grow, on average,
  for the game to reach 100,000 visits in 30 days. The smaller the gap,
  the likelier the breakout.
* fav / sess: the share of visits that became favorites and the average
  session length. Staying power shows, noisily, in these two numbers.
* drift: the whole platform's drift that week, measured as the median
  late-half / early-half daily visits of the established games (>=25,000
  visits). It tells the program what kind of week this is, and therefore
  how many breakouts to expect: a viral week (drift >= 1.15) has 11-18,
  a normal week (0.99-1.15) has 4-8, a quiet week (0.90-0.99) has 2-4,
  and a week with drift at or below 0.90 has none -- so the program
  outputs an empty list there, because any pick scores zero.

The shortlist length follows the week kind (viral 10, normal 5, quiet 3,
none 0) and every pick must clear a small probability floor, so the
program never pads its list with guesses: each extra wrong pick dilutes
the score, and on a week where nothing breaks out the empty list is the
only answer that scores.

Interface
---------
For each test the grader mounts one snapshot at /input/<id>.in and the
program writes its answer to /output/<id>.out. The program finds the
input by listing the input directory, which the grader also names in
the environment as MAKEFUN_INPUT_DIR (and the output directory as
MAKEFUN_OUTPUT_DIR); those variables are read first, so the program
works under every driver. If no input directory exists it reads one
snapshot from stdin and writes the answer to stdout instead. INPUT_DIR
and OUTPUT_DIR environment variables override the two directories
(handy for local testing). A single input path may also be given as the
first argument, with an optional output path as the second.

The program is deterministic (ties break by game id), uses only the
Python standard library, makes no network calls and reads nothing
outside the snapshot it is handed.
"""

import json
import math
import os
import sys

# ---------------------------------------------------------------------------
# Fitted model (logistic regression on the kit's 12 public practice
# snapshots, 2,325 eligible games, 68 breakouts; standardized features).
# ---------------------------------------------------------------------------

FEATURES = [
    "log_recent", "log_visits", "slope14", "r2", "slope_pre", "slope_nz",
    "jump", "first_nz", "max_jump", "gap_ratio", "log_proj", "fav", "sess",
    "spike", "log_age", "new", "nz_days", "drift",
]

WEIGHTS = [
    0.422832, 0.095829, -0.322558, -0.02186, 0.017508, 0.976606,
    -0.264071, 0.14361, -1.26658, -0.388457, 0.730012, 0.369611,
    0.364821, 0.382402, -0.224153, 0.220773, -0.008043, 0.663425,
]

BIAS = -5.263366

MEANS = [
    2.046495, 3.50054, 0.123526, 0.409214, 0.099876, 0.01549,
    0.622387, 1.975911, 0.254123, 1.447745, 4.06295, 0.052326,
    0.457272, 0.205903, 1.585907, 0.095484, 0.852258, 1.005957,
]

SDS = [
    0.671468, 0.571093, 0.204319, 0.299962, 0.219931, 0.081932,
    1.002675, 0.675122, 0.376509, 0.685733, 0.655519, 0.029316,
    0.241749, 0.183199, 0.64315, 0.293882, 0.287697, 0.138135,
]

# Decision rule: probability floor, and the shortlist cap per week kind.
FLOOR = 0.05
NONE_DRIFT = 0.90    # at or below: a week where nothing breaks out
NORMAL_DRIFT = 0.99  # at or above: a normal week
VIRAL_DRIFT = 1.15   # at or above: a viral week
MAX_PICKS = {"quiet": 3, "normal": 5, "viral": 10, "none": 0}

ELIGIBLE_VISITS = 25000   # a game is eligible only below this many visits
TARGET_VISITS = 100000    # a breakout reaches this many visits in 30 days
MAX_PICKS_TOTAL = 10


def loglin(xs, ys):
    """Least-squares slope and R^2 of ys on xs. Returns (slope, r2)."""
    n = len(xs)
    if n < 3:
        return 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0, 0.0
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (my + slope * (x - mx))) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return slope, r2


def platform_drift(games):
    """Median late-half / early-half daily visits of the established games
    (>=25,000 visits). Falls back to all games, then to 1.0 (flat)."""
    def median_ratio(gs):
        ratios = []
        for g in gs:
            d = g.get("daily_visits") or []
            n = len(d)
            if n == 0:
                continue
            h = max(1, n // 2)
            first = sum(d[:h]) / h
            late = sum(d[h:]) / max(1, n - h)
            if first > 0:
                ratios.append(late / first)
        if not ratios:
            return None
        ratios.sort()
        return ratios[len(ratios) // 2]

    established = [g for g in games if (g.get("visits") or 0) >= ELIGIBLE_VISITS]
    value = median_ratio(established) if len(established) >= 10 else None
    if value is None:
        value = median_ratio(games)
    return 1.0 if value is None else value


def game_features(game, drift):
    """The 18 model features for one game, in FEATURES order."""
    d = [float(x) for x in (game.get("daily_visits") or [])]
    n = len(d)
    visits = float(game.get("visits") or 0)
    favorites = float(game.get("favorites") or 0)
    fav = favorites / visits if visits > 0 else 0.0
    session = float(game.get("avg_session_min") or 0)
    age = float(game.get("days_since_release") or 1)

    recent = sum(d[-3:]) / 3.0 if n else 0.0
    h = max(1, n // 2)
    mid = sum(d[h:n - 3]) / max(1, n - 3 - h) if n > 3 else recent
    early = sum(d[:h]) / h if n else 0.0
    total14 = sum(d)

    logs = [math.log(x + 1.0) for x in d]
    slope14, r2 = loglin(list(range(n)), logs)
    slope_pre, _ = loglin(list(range(max(0, n - 3))), logs[:n - 3])

    nz = [(i, math.log(x)) for i, x in enumerate(d) if x > 0]
    if len(nz) >= 4:
        slope_nz, _ = loglin([i for i, _ in nz], [y for _, y in nz])
    else:
        slope_nz = 0.0

    first11 = sorted(d[:n - 3]) if n > 3 else sorted(d)
    med = first11[len(first11) // 2] if first11 else 0.0
    jump = math.log10((max(d[-3:]) + 1.0) / (med + 1.0)) if n else 0.0

    first_nz = next((x for x in d if x > 0), 0.0)

    # Biggest single-day jump, ignoring jumps from zero (a new launch's
    # first day). Spike traps jump 20-40x in a day; steady growers stay
    # under about 2x.
    max_jump = 1.0
    for i in range(n - 1):
        if d[i] >= 20:
            max_jump = max(max_jump, d[i + 1] / d[i])

    # How many times must the recent daily level grow, on average, for the
    # game to reach the breakout target in 30 days?
    need_daily = (TARGET_VISITS - visits) / 30.0
    gap_ratio = math.log10(max(need_daily, 1.0) / (recent + 1.0))

    # Conservative 30-day projection: the recent level grown at the fitted
    # nonzero-day slope (capped), level capped, no decay.
    rate = min(max(slope_nz, 0.0), 0.12)
    level = recent
    projected = 0.0
    for _ in range(30):
        projected += level
        level = min(level * (1.0 + rate), 20000.0)
    log_proj = math.log10(visits + projected + 1.0)

    return {
        "log_recent": math.log10(recent + 1.0),
        "log_visits": math.log10(visits + 1.0),
        "slope14": slope14,
        "r2": r2,
        "slope_pre": slope_pre,
        "slope_nz": slope_nz,
        "jump": jump,
        "first_nz": math.log10(first_nz + 1.0),
        "max_jump": math.log10(max_jump),
        "gap_ratio": gap_ratio,
        "log_proj": log_proj,
        "fav": min(fav, 0.15),
        "sess": min(session, 30.0) / 30.0,
        "spike": (max(d) / total14) if total14 else 0.0,
        "log_age": math.log10(age + 1.0),
        "new": 1.0 if age <= 3 else 0.0,
        "nz_days": len(nz) / 14.0,
        "drift": drift,
    }


def breakout_probability(features):
    """Logistic model score for one game's feature dict."""
    z = BIAS
    for name, weight, mean, sd in zip(FEATURES, WEIGHTS, MEANS, SDS):
        z += weight * (features[name] - mean) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


def rank_snapshot(snapshot):
    """Return the ranked shortlist of game ids for one snapshot."""
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    if drift <= NONE_DRIFT:
        kind = "none"
    elif drift >= VIRAL_DRIFT:
        kind = "viral"
    elif drift >= NORMAL_DRIFT:
        kind = "normal"
    else:
        kind = "quiet"
    cap = MAX_PICKS[kind]

    scored = []
    for game in games:
        visits = game.get("visits")
        if visits is None or visits >= ELIGIBLE_VISITS:
            continue
        gid = game.get("id")
        if not isinstance(gid, str):
            continue
        features = game_features(game, drift)
        scored.append((breakout_probability(features), gid))

    # Highest probability first; ties break by game id so the output is
    # identical on every run.
    scored.sort(key=lambda item: (-item[0], item[1]))
    picks = [gid for prob, gid in scored if prob >= FLOOR][:cap]
    return picks[:MAX_PICKS_TOTAL]


def find_cases(input_dir):
    """All snapshot files to read: every *.in file under input_dir."""
    try:
        names = sorted(os.listdir(input_dir))
    except OSError:
        return []
    return [os.path.join(input_dir, name) for name in names
            if name.endswith(".in")]


def main(argv):
    # Where the snapshot lives and where the answer goes. The grader
    # mounts the case directory at /input and expects the answer at
    # /output, and it also names both directories in the environment
    # (MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR): on the grader's own
    # drivers those variables carry the real paths, so read them first
    # and only fall back to the literal /input and /output. INPUT_DIR
    # and OUTPUT_DIR are a local-testing override.
    input_dir = (
        os.environ.get("MAKEFUN_INPUT_DIR")
        or os.environ.get("INPUT_DIR")
        or "/input"
    )
    output_dir = (
        os.environ.get("MAKEFUN_OUTPUT_DIR")
        or os.environ.get("OUTPUT_DIR")
        or "/output"
    )

    if len(argv) > 1:
        # Explicit paths: main.py <input> [<output>]
        cases = [(argv[1], argv[2] if len(argv) > 2 else None)]
    else:
        cases = []
        for path in find_cases(input_dir):
            stem = os.path.basename(path)[:-3]
            cases.append((path, os.path.join(output_dir, stem + ".out")))

    if not cases:
        # No mounted input: read one snapshot from stdin, answer on stdout.
        text = sys.stdin.read()
        if not text.strip():
            sys.stdout.write(json.dumps({"ranked": []}) + "\n")
            return 0
        snapshot = json.loads(text)
        sys.stdout.write(json.dumps({"ranked": rank_snapshot(snapshot)}) + "\n")
        return 0

    for in_path, out_path in cases:
        try:
            with open(in_path, "r", encoding="utf-8") as handle:
                snapshot = json.load(handle)
            answer = {"ranked": rank_snapshot(snapshot)}
        except (OSError, ValueError):
            # One unreadable snapshot must not abort the whole run: answer
            # it with an empty list and keep going with the other cases.
            answer = {"ranked": []}
        if out_path is None:
            sys.stdout.write(json.dumps(answer) + "\n")
        else:
            os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(answer) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
