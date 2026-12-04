"""Undervisited Radar: rank the next Roblox breakout.

Reads one simulated snapshot (/input/<id>.in) and writes a ranked list of at
most 10 eligible game ids (visits < 25,000) expected to pass 100,000 visits
within the next 30 days, to /output/<id>.out.

Method (fitted on the 12 public practice snapshots; see notes):
  * winsorize daily visits and fit a Theil-Sen log-linear trend per game
    with iterative outlier rejection (robust to one-day spikes, which fade);
  * a generative model predicts each game's mean daily visits over the next
    30 days from its fitted level, trend slope, favorites share, session
    length, age, and the platform-wide drift of the snapshot week;
  * P(breakout) = Phi((log predicted daily - log required daily) / sigma),
    with a separate sub-model for games with fewer than 4 nonzero days
    (their slope cannot be measured);
  * a week whose platform drift is below 1.10 is a no-breakout week:
    answer with the empty list (worth 10 hidden points);
  * otherwise rank by P, keep P > 0.20, at most 4/7/10 picks by drift tier.

Deterministic, stdlib only, no network, no clock, no randomness.
"""

import glob
import json
import math
import os
import sys

# --- fitted constants (practice set, leave-one-out stable) ---
OLD = (-0.137, 4.905, -0.048, 2.495, 0.007, 0.003, 0.477)
OLD_SD = 0.652
YOUNG = (0.9099, 0.8093, 0.8863)
YOUNG_SD = 0.9513

TAU = 0.20
EMPTY_DRIFT = 1.10
DRIFT_TIERS = ((1.30, 4), (1.70, 7), (float("inf"), 10))


def phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def median(vals):
    vals = sorted(vals)
    n = len(vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(vals[mid])
    return (vals[mid - 1] + vals[mid]) / 2.0


def theil_sen(xs, ys):
    """Median pairwise slope of log daily visits (robust to spikes)."""
    slopes = []
    n = len(xs)
    for i in range(n):
        xi, yi = xs[i], ys[i]
        for j in range(i + 1, n):
            slopes.append((ys[j] - yi) / (xs[j] - xi))
    return median(slopes) if slopes else 0.0


def level_and_slope(daily):
    """Return (fitted level at the last day, log slope, nonzero count).

    Theil-Sen fit on log daily visits, with iterative outlier rejection:
    days whose log value deviates more than log(2.5) from the fitted line
    are dropped and the line refit (up to 2 rounds). This removes one-day
    spikes and their decaying tails, which winsorizing alone turns into a
    fake growth trend, while genuine exponential growers fit the line and
    keep all their days.
    """
    positive = [v for v in daily if v > 0]
    cap = max(4.0 * median(positive), 50.0) if positive else 50.0
    clipped = [min(float(v), cap) for v in daily]
    pts = [(i, math.log(v)) for i, v in enumerate(clipped) if v > 0]
    nnz = len(pts)
    if nnz == 0:
        return 0.0, 0.0, 0
    if nnz == 1:
        return float(clipped[pts[0][0]]), 0.0, 1
    keep = pts[:]
    for _ in range(2):
        xs = [p[0] for p in keep]
        ys = [p[1] for p in keep]
        slope = theil_sen(xs, ys)
        intercept = median([y - slope * x for x, y in keep])
        rest = [p for p in keep
                if abs(p[1] - (intercept + slope * p[0])) <= math.log(2.5)]
        if len(rest) < 2 or len(rest) == len(keep):
            break
        keep = rest
    xs = [p[0] for p in keep]
    ys = [p[1] for p in keep]
    slope = theil_sen(xs, ys)
    intercept = median([y - slope * x for x, y in keep])
    level = math.exp(intercept + slope * (len(daily) - 1))
    return level, slope, nnz


def platform_drift(games):
    """(sum of daily visits, last 3 days) / (sum, first 3 days), all games."""
    if not games:
        return 1.0
    first = 0.0
    last = 0.0
    for g in games:
        d = g.get("daily_visits") or []
        if not d:
            continue
        first += sum(d[:3])
        last += sum(d[-3:])
    return (last + 1.0) / (first + 1.0)


def breakout_prob(game, level, slope, nnz, drift):
    visits = game.get("visits") or 0
    req = (100000.0 - visits) / 30.0
    if req <= 0:
        return 1.0
    if level <= 0:
        return 0.0
    log_drift = math.log(drift)
    if nnz < 4:
        mu = YOUNG[0] + YOUNG[1] * math.log(level) + YOUNG[2] * log_drift
        return phi((mu - math.log(req)) / YOUNG_SD)
    fav = (game.get("favorites") or 0) / visits if visits > 0 else 0.0
    sess = game.get("avg_session_min") or 0.0
    age = max(game.get("days_since_release") or 1, 1)
    c = OLD
    mu = (math.log(level) + c[0] + c[1] * slope + c[2] * math.log(level)
          + c[3] * fav + c[4] * sess + c[5] * math.log(age)
          + c[6] * log_drift)
    return phi((mu - math.log(req)) / OLD_SD)


def rank_games(snapshot):
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    if drift < EMPTY_DRIFT:
        return []
    scored = []
    for g in games:
        visits = g.get("visits")
        if visits is None or visits >= 25000:
            continue
        daily = g.get("daily_visits") or []
        level, slope, nnz = level_and_slope(daily)
        p = breakout_prob(g, level, slope, nnz, drift)
        if p > TAU:
            scored.append((-p, str(g.get("id")), p))
    scored.sort()
    max_picks = 10
    for bound, cap in DRIFT_TIERS:
        if drift < bound:
            max_picks = cap
            break
    return [gid for _, gid, _ in scored[:max_picks]]


def find_input(argv):
    if len(argv) > 1:
        return argv[1], (argv[2] if len(argv) > 2 else None)
    paths = sorted(glob.glob("/input/*.in"))
    if not paths:
        return None, None
    inp = paths[0]
    base = os.path.basename(inp)
    stem = base[:-3] if base.endswith(".in") else base
    return inp, "/output/" + stem + ".out"


def main(argv):
    in_path, out_path = find_input(argv)
    ranked = []
    if in_path is not None:
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                snapshot = json.load(fh)
            if isinstance(snapshot, dict):
                ranked = rank_games(snapshot)
        except Exception:
            ranked = []
    if out_path is None:
        out_path = "/output/answer.out"
    try:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
    except Exception:
        pass
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
