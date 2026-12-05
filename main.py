# Undervisited Radar — rank the next Roblox breakout.
#
# Reads one snapshot JSON from /input/<id>.in and writes a ranked shortlist of
# at most 10 game ids to /output/<id>.out: the games under 25,000 total visits
# this program expects to pass 100,000 visits within 30 days.
#
# How it decides: a gradient-boosted tree ensemble (200 trees, depth 4) fitted
# on the 12 public practice snapshots, shipped as model.json beside this file.
# Each eligible game is scored with 16 features drawn from its record — recent
# visit level, growth slope and its consistency, favorites share, session
# length, age, spike shape — and the ensemble estimates its chance of breaking
# out. The shortlist length follows the expected number of breakouts in the
# snapshot (the sum of the chances, rounded, at most 10). One exception: when
# the whole platform is drifting down (the totals of the last 3 days against
# the first 3, overall and among games at least 60 days old), the week is one
# of the dead weeks in which nothing breaks out, and the answer is empty.
#
# Pure Python 3.13 standard library, deterministic, no network, no randomness.

import json
import math
import os
import sys
from bisect import bisect_left

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, 'model.json'), 'r', encoding='utf-8') as fh:
    MODEL = json.load(fh)


def _median(values):
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2.0


def _log_slope(values):
    # Least-squares slope of log(v + 1) against the day index.
    ys = [math.log(v + 1.0) for v in values]
    m = len(ys)
    if m < 2:
        return 0.0
    xm = (m - 1) / 2.0
    ym = sum(ys) / m
    sxx = sum((x - xm) ** 2 for x in range(m))
    if sxx == 0:
        return 0.0
    return sum((x - xm) * (y - ym) for x, y in enumerate(ys)) / sxx


def game_features(g):
    d = [float(v) for v in g['daily_visits']]
    n = len(d)
    last3 = sum(d[-3:]) / 3.0
    last7 = sum(d[-7:]) / min(7, n)
    prev3 = sum(d[-6:-3]) / 3.0 if n >= 6 else 1.0
    tail = d[-10:]
    slope = _log_slope(tail)
    inc = sum(1 for a, b in zip(tail, tail[1:]) if b > a)
    frac_inc = inc / max(len(tail) - 1, 1)
    favr = g['favorites'] / max(g['visits'], 1)
    sess = float(g['avg_session_min'])
    spike = min(d[-1] / (_median(d[:-1]) + 1.0), 50.0) if n > 1 else 1.0
    nz = sum(1 for v in d if v > 0)
    return [
        math.log(last3 + 1.0),
        math.log(last7 + 1.0),
        slope,
        frac_inc,
        favr * 100.0,
        sess,
        sess * favr * 100.0,
        math.log(g['days_since_release']),
        math.log(g['visits'] + 1.0),
        math.log(spike),
        max(d) / max(sum(d), 1.0),
        math.log(last3 / (prev3 + 1.0) + 1.0),
        float(nz),
        last3 / max((100000 - g['visits']) / 30.0, 1.0),
        _log_slope(d[-5:]),
        sum(d[-3:]) / max(sum(d), 1.0),
    ]


def breakout_chance(features):
    edges = MODEL['edges']
    binned = [bisect_left(edges[j], features[j]) for j in range(len(features))]
    total = MODEL['f0']
    for tree in MODEL['trees']:
        node = tree
        while 'v' not in node:
            node = node['l'] if binned[node['f']] <= node['t'] else node['r']
        total += MODEL['lr'] * node['v']
    return 1.0 / (1.0 + math.exp(-total))


def _drift(games):
    first = sum(sum(g['daily_visits'][:3]) for g in games)
    last = sum(sum(g['daily_visits'][-3:]) for g in games)
    return last / max(first, 1)


def rank_snapshot(snapshot):
    games = snapshot['games']
    drift_all = _drift(games)
    old = [g for g in games if g['days_since_release'] >= 60]
    drift_old = _drift(old) if old else 1.0
    if drift_all < 1.08 and drift_old < 1.01:
        return []
    scored = []
    for g in games:
        if g['visits'] >= 25000:
            continue
        scored.append((breakout_chance(game_features(g)), g['id']))
    scored.sort(reverse=True)
    expected = sum(p for p, _ in scored)
    k = int(min(10, max(0, round(expected))))
    return [gid for _, gid in scored[:k]]


def main():
    in_dir = '/input' if os.path.isdir('/input') else os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = '/output' if os.path.isdir('/output') else os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith('.in'):
            continue
        with open(os.path.join(in_dir, name), 'r', encoding='utf-8') as fh:
            snapshot = json.load(fh)
        picks = rank_snapshot(snapshot)
        out_name = name[:-3] + '.out'
        with open(os.path.join(out_dir, out_name), 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'ranked': picks}) + '\n')


if __name__ == '__main__':
    sys.exit(main())
