"""Undervisited Radar: rank the games likeliest to break out next.

Reads each snapshot in /input/<id>.in, scores every eligible game
(visits < 25,000) with a gradient-boosted model shipped as model.json,
and writes a ranked list of at most 10 ids to /output/<id>.out.

Pure Python 3.13 standard library. Deterministic: no randomness, no
clock, ties broken by game id.
"""

import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ELIGIBLE_MAX_VISITS = 25000
BREAKOUT_TARGET = 100000
MAX_PICKS = 10

# A week where nothing breaks out shows the whole platform sagging:
# established games and old games both pull less traffic in their last
# three days than in their first three.  On the twelve practice weeks
# the nothing-weeks sit at est_drift <= 0.89 and old_drift <= 0.94,
# while every breakout week has est_drift >= 0.98 and old_drift >= 1.07.
NOTHING_MIN_GAMES = 50
NOTHING_EST_DRIFT = 0.93
NOTHING_OLD_DRIFT = 1.00


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _lin_slope(xs):
    """Least-squares slope of xs against its own index."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = _mean(xs)
    num = sum((i - mx) * (x - my) for i, x in enumerate(xs))
    den = sum((i - mx) ** 2 for i in range(n))
    return num / den if den else 0.0


def _trend_corr(xs):
    """Pearson correlation of xs against its own index."""
    n = len(xs)
    if n < 3:
        return 0.0
    mx = (n - 1) / 2.0
    my = _mean(xs)
    sxy = sum((i - mx) * (x - my) for i, x in enumerate(xs))
    sxx = sum((i - mx) ** 2 for i in range(n))
    syy = sum((x - my) ** 2 for x in xs)
    if sxx <= 0 or syy <= 0:
        return 0.0
    return sxy / math.sqrt(sxx * syy)


def _std(xs):
    n = len(xs)
    if n < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / n)


def game_features(g):
    """Sixteen numeric features describing one game's snapshot record."""
    d = g["daily_visits"]
    m = len(d)
    v = g["visits"]
    fav = g["favorites"]
    sess = g["avg_session_min"]
    age = g["days_since_release"]

    lg = [math.log1p(x) for x in d]
    last3 = d[-3:] if m >= 3 else d
    first3 = d[:3]
    mean_last3 = _mean(last3)
    mean_first3 = _mean(first3)
    if m >= 7:
        mean_first7 = _mean(d[:7])
        mean_last7 = _mean(d[-7:])
    else:
        mean_first7 = mean_first3
        mean_last7 = mean_last3
    total_daily = sum(d)
    peak = max(d) if m else 0
    need_daily = max(BREAKOUT_TARGET - v, 0) / 30.0
    half = m // 2

    return [
        math.log1p(mean_last3),                                    # recent level
        math.log1p(d[-1] if m else 0),                             # last day level
        _lin_slope(lg),                                            # growth slope
        _trend_corr(lg),                                           # growth consistency
        math.log((mean_last3 + 1.0) / (mean_first3 + 1.0)),        # recent vs first days
        fav / max(v, 1),                                           # favorites rate
        sess,                                                      # session length
        math.log1p(age),                                           # age
        math.log1p(v),                                             # total visits
        math.log((need_daily + 1.0) / (mean_last3 + 1.0)),         # needed vs current pace
        (d[-1] / peak) if peak > 0 else 0.0,                       # spike still at peak?
        math.log((mean_last7 + 1.0) / (mean_first7 + 1.0)),        # last week vs first week
        _std([lg[i + 1] - lg[i] for i in range(m - 1)]),           # day-to-day volatility
        (sum(1 for x in d if x > 0) / m) if m else 0.0,            # active-day share
        (sum(last3) / total_daily) if total_daily > 0 else 0.0,    # recency concentration
        (_lin_slope(lg[half:]) - _lin_slope(lg[:half])) if m >= 6 else 0.0,  # acceleration
    ]


def _drift_ratio(games):
    first = sum(sum(g["daily_visits"][:3]) for g in games)
    last = sum(sum(g["daily_visits"][-3:]) for g in games)
    return (last / first) if first > 0 else None


def is_nothing_week(games):
    """True when the platform-wide sag says no game will break out."""
    if len(games) < NOTHING_MIN_GAMES:
        return False
    est = [g for g in games if g["visits"] >= ELIGIBLE_MAX_VISITS]
    old = [g for g in games if g["days_since_release"] >= 60]
    if len(est) < 20 or len(old) < 20:
        return False
    est_drift = _drift_ratio(est)
    old_drift = _drift_ratio(old)
    if est_drift is None or old_drift is None:
        return False
    return est_drift < NOTHING_EST_DRIFT and old_drift < NOTHING_OLD_DRIFT


def _sigmoid(s):
    if s >= 0:
        return 1.0 / (1.0 + math.exp(-s))
    e = math.exp(s)
    return e / (1.0 + e)


def predict_proba(feats, model):
    """Sum the leaf values of every boosted tree, then squash."""
    s = model["init"]
    lr = model["lr"]
    for tree in model["trees"]:
        feat = tree["f"]
        thr = tree["t"]
        left = tree["l"]
        right = tree["r"]
        val = tree["v"]
        node = 0
        while feat[node] >= 0:
            node = left[node] if feats[feat[node]] <= thr[node] else right[node]
        s += lr * val[node]
    return _sigmoid(s)


def rank_games(games, model):
    if is_nothing_week(games):
        return []
    scored = []
    for g in games:
        if g["visits"] < ELIGIBLE_MAX_VISITS:
            p = predict_proba(game_features(g), model)
            scored.append((p, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    expected = sum(p for p, _ in scored)
    k = int(expected + 0.5)
    # An empty list can only win in a nothing week, and is_nothing_week
    # has already handled those: in any other week, name at least the
    # single likeliest game rather than nobody at all.
    if scored:
        k = max(1, k)
    k = max(0, min(MAX_PICKS, k))
    return [gid for _, gid in scored[:k]]


def main():
    with open(os.path.join(HERE, "model.json"), encoding="utf-8") as f:
        model = json.load(f)
    os.makedirs("/output", exist_ok=True)
    for name in sorted(os.listdir("/input")):
        if not name.endswith(".in"):
            continue
        with open(os.path.join("/input", name), encoding="utf-8-sig") as f:
            snap = json.load(f)
        ranked = rank_games(snap["games"], model)
        out_path = os.path.join("/output", name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
