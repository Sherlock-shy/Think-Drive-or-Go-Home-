"""Results for every battery size, the battery-blind ablation and the 3-action run, from the one-time scoring.

python verdict_all.py <eval_fresh.json>
Labels: "<size>_<variant>_seed<k>@<sel|final>" (variant: full, blind, 3a) and "<size>:<rule>".
Intervals: two-level paired bootstrap (seeds, then maps), 95%. McNemar: exact, per seed.
"""
import json
import math
import random
import statistics as st
import sys
from collections import defaultdict

import numpy as np

rows = json.load(open(sys.argv[1], encoding="utf-8"))
NP_RNG = np.random.default_rng(0)
arms, rules = defaultdict(dict), {}
for r in rows:
    if "@" in r["label"]:
        run, which = r["label"].split("@")
        name, seed = run.rsplit("_seed", 1)
        arms[f"{name}@{which}"][int(seed)] = r
    else:
        rules[r["label"]] = r
SIZES = ("small", "medium", "large")
RULES = ("NeverAsk", "AskWhenClear", "AskWhenClear+home", "AskWhenClear+ideal", "AlwaysAskWait", "PeriodicAsk3",
         "ConfidenceThreshold0.5", "HandTunedRule", "AlwaysAskDrive")


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def unsafe(r):
    return (r["endings"].get("shield", 0) + r["endings"].get("battery_dead", 0)) / r["n_maps"]


def line(name, runs):
    runs = list(runs)
    k, n = sum(sum(r["per_map_success"]) for r in runs), sum(r["n_maps"] for r in runs)
    lo, hi = wilson(k, n)
    sd = f"+-{st.stdev([r['success'] for r in runs]):.3f} ({len(runs)} seeds)" if len(runs) > 1 else ""
    home = st.mean(r["endings"].get("home_no_object", 0) / r["n_maps"] for r in runs)
    print(f"  {name:26s} {k / n:.3f} [{lo:.3f},{hi:.3f}] {sd:20s} unsafe {st.mean(unsafe(r) for r in runs):.3f}  "
          f"home-empty {home:.3f}  SPL {st.mean(r['spl'] for r in runs):.3f}  Wh {st.mean(r['energy_wh'] for r in runs):.3f}  "
          f"calls {st.mean(r['calls'] for r in runs):.2f}  reward {st.mean(r['reward'] for r in runs):.2f}")


def boot(per_seed, n_boot=4000):
    """Two-level bootstrap of the mean paired difference: resample seeds, then maps within each seed.
    Each map's difference is -1, 0 or +1, so resampling n maps is one multinomial draw over those 3 values
    (the same distribution as drawing maps with replacement, but fast)."""
    d = [np.asarray(x) for x in per_seed]
    n = len(d[0])
    assert all(len(x) == n for x in d)
    probs = np.array([[np.mean(x == -1), np.mean(x == 0), np.mean(x == 1)] for x in d])
    point = float(np.mean([x.mean() for x in d]))
    seed_idx = NP_RNG.integers(len(d), size=(n_boot, len(d)))
    counts = NP_RNG.multinomial(n, probs[seed_idx])
    bs = np.sort(((counts[..., 2] - counts[..., 0]) / n).mean(axis=1))
    return point, float(bs[int(0.025 * n_boot)]), float(bs[int(0.975 * n_boot)])


def mcnemar_sig(a, b):
    x = sum(1 for p, q in zip(a, b) if p and not q)
    y = sum(1 for p, q in zip(a, b) if q and not p)
    n = x + y
    if n == 0:
        return False
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n) < 0.05


def vs_rule(arm, rule):
    per = [[a - b for a, b in zip(r["per_map_success"], rule["per_map_success"])] for _, r in sorted(arms[arm].items())]
    sig = sum(mcnemar_sig(r["per_map_success"], rule["per_map_success"]) for r in arms[arm].values())
    return boot(per), sig, len(per)


def paired(arm_a, arm_b):
    seeds = sorted(set(arms[arm_a]) & set(arms[arm_b]))
    per = [[a - b for a, b in zip(arms[arm_a][s]["per_map_success"], arms[arm_b][s]["per_map_success"])] for s in seeds]
    return boot(per), seeds


print(f"fresh maps: {rows[0]['n_maps']} (test split, seed 0, from map {rows[0]['first_map']})")
gaps = {}
for size in SIZES:
    print(f"\n=== {size} battery")
    for v in ("full", "blind", "3a"):
        for which in ("sel", "final"):
            if f"{size}_{v}@{which}" in arms:
                line(f"DQN {v} @{which}", arms[f"{size}_{v}@{which}"].values())
    for rule in RULES:
        if f"{size}:{rule}" in rules:
            line(rule, [rules[f"{size}:{rule}"]])
    print(f"  paired gaps, DQN full @sel minus:")
    for rule in RULES:
        if f"{size}:{rule}" in rules and f"{size}_full@sel" in arms:
            (p, lo, hi), sig, n = vs_rule(f"{size}_full@sel", rules[f"{size}:{rule}"])
            gaps[(size, rule)] = (p, lo, hi)
            print(f"    {rule:24s} {p:+.3f} [{lo:+.3f}, {hi:+.3f}]  McNemar p<0.05 in {sig}/{n} seeds")
    if f"{size}_blind@sel" in arms:
        (p, lo, hi), seeds = paired(f"{size}_full@sel", f"{size}_blind@sel")
        gaps[(size, "ablation")] = (p, lo, hi)
        print(f"  ablation, full minus blind (seeds {seeds}): {p:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    if f"{size}_3a@sel" in arms:
        (p, lo, hi), seeds = paired(f"{size}_3a@sel", f"{size}_full@sel")
        print(f"  3 actions minus 4 actions (seeds {seeds}): {p:+.3f} [{lo:+.3f}, {hi:+.3f}]")

print("\n=== asking by battery size (selected checkpoints; LLM calls per episode)")
for size in SIZES:
    full = arms.get(f"{size}_full@sel", {})
    if full:
        per = [r["calls"] for r in full.values()]
        none = [r["ask_rate"]["none"] or 0 for r in full.values()]
        clear = [r["ask_rate"]["clear"] or 0 for r in full.values()]
        aaw = rules.get(f"{size}:AlwaysAskWait", {}).get("calls")
        print(f"  {size:6s} DQN calls {st.mean(per):.2f} (seeds {min(per):.2f}-{max(per):.2f}); asks at clear clues "
              f"{st.mean(clear):.2f}, at no-clue moments {st.mean(none):.3f}; AlwaysAskWait calls {aaw}")

print("\n=== VERDICTS (written before scoring)")
if ("small", "AlwaysAskWait") in gaps:
    p, lo, hi = gaps[("small", "AlwaysAskWait")]
    dq = st.mean(unsafe(r) for r in arms["small_full@sel"].values())
    aw = unsafe(rules["small:AlwaysAskWait"])
    print(f"  H-battery, small: success vs AlwaysAskWait {p:+.3f} [{lo:+.3f}, {hi:+.3f}]; unsafe endings DQN {dq:.3f} vs "
          f"AlwaysAskWait {aw:.3f} -> {'YES' if lo > -0.02 and dq < aw else 'NO'} (fewer failures at similar or higher success)")
if "small_full@sel" in arms and "large_full@sel" in arms:
    cs = st.mean(r["calls"] for r in arms["small_full@sel"].values())
    cl = st.mean(r["calls"] for r in arms["large_full@sel"].values())
    print(f"  H-battery, large: DQN calls small {cs:.2f} -> large {cl:.2f} (AlwaysAskWait large "
          f"{rules.get('large:AlwaysAskWait', {}).get('calls')}) -> {'rises' if cl > cs else 'does NOT rise'}")
abl = [gaps.get((s, "ablation")) for s in SIZES]
if abl[0]:
    p, lo, hi = abl[0]
    trend = all(abl[i] and abl[i + 1] and abl[i][0] >= abl[i + 1][0] for i in range(2))
    print(f"  H-ablation: small full minus blind {p:+.3f} [{lo:+.3f}, {hi:+.3f}] -> {'YES' if lo > 0 else 'NO'} (lower bound > 0); "
          f"gap shrinks with battery size: {'YES' if trend else 'NO'} "
          f"({', '.join(f'{s} {a[0]:+.3f}' for s, a in zip(SIZES, abl) if a)})")
