"""The main all-battery results again, with the crossed bootstrap (crossed_boot.py), next to the nested intervals
reported first (verdict_all.py). Same one-time scoring file; nothing is re-run. Added 27 Nov, after the review of
the wait-or-drive test found that the nested intervals are too narrow when every network plays the same maps.

python experiments/results/final_recipe/_analysis/verdict_crossed.py experiments/results/final_recipe/_analysis/eval_fresh3000.json
Success gaps in points. "cautious" = mean +- t(seeds - 1) x the random-effects standard error.
"""
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crossed_boot import Crossed, cautious, nested_binary  # noqa: E402

rows = json.load(open(sys.argv[1], encoding="utf-8"))
arms, rules = defaultdict(dict), {}
for r in rows:
    if "@" in r["label"]:
        run, which = r["label"].split("@")
        name, seed = run.rsplit("_seed", 1)
        arms[f"{name}@{which}"][int(seed)] = r
    else:
        rules[r["label"]] = r
N = rows[0]["n_maps"]
CB = Crossed(N)
RNG = np.random.default_rng(1)
SIZES = ("small", "medium", "large")
RULES = ("NeverAsk", "AskWhenClear", "AskWhenClear+home", "AskWhenClear+ideal", "AlwaysAskWait", "PeriodicAsk3",
         "ConfidenceThreshold0.5", "HandTunedRule", "AlwaysAskDrive")


def arr(r):
    return np.asarray(r["per_map_success"], dtype=float)


def excl(lo, hi):
    return "excludes 0" if lo > 0 or hi < 0 else "includes 0"


def mcnemar_row(d):
    """Exact McNemar p-value from one row of per-map differences (+1: only the first succeeded; -1: only the second)."""
    x, y = int((d == 1).sum()), int((d == -1).sum())
    n = x + y
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)


def line(label, D):
    p, lo, hi = CB.interval(D)
    _, nlo, nhi = nested_binary(D, RNG)
    _, clo, chi = cautious(D)
    sig = sum(mcnemar_row(d) < 0.05 for d in D)
    flag = "   <- CHANGED" if excl(nlo, nhi) != excl(lo, hi) else ""
    print(f"  {label:42s} {p * 100:+6.2f}  nested [{nlo * 100:+.2f}, {nhi * 100:+.2f}]  crossed [{lo * 100:+.2f}, "
          f"{hi * 100:+.2f}] {excl(lo, hi)}  cautious [{clo * 100:+.2f}, {chi * 100:+.2f}] {excl(clo, chi)}  "
          f"McNemar p<0.05 in {sig}/{len(D)}; per network {', '.join(f'{x * 100:+.2f}' for x in D.mean(axis=1))}{flag}")
    return p, lo, hi, clo, chi


def unsafe(r):
    return (r["endings"].get("shield", 0) + r["endings"].get("battery_dead", 0)) / r["n_maps"]


res = {}
for size in SIZES:
    full = arms.get(f"{size}_full@sel", {})
    seeds = sorted(full)
    print(f"\n=== {size} battery: DQN with full inputs ({len(seeds)} networks), success gaps in points")
    for rule in RULES:
        if f"{size}:{rule}" in rules:
            res[(size, rule)] = line(f"DQN minus {rule}", np.array([arr(full[s]) - arr(rules[f'{size}:{rule}']) for s in seeds]))
    blind = arms.get(f"{size}_blind@sel", {})
    common = sorted(set(full) & set(blind))
    if common:
        res[(size, "ablation")] = line(f"full minus blind (seeds {common[0]}-{common[-1]})",
                                       np.array([arr(full[s]) - arr(blind[s]) for s in common]))
    a3 = arms.get(f"{size}_3a@sel", {})
    if a3:
        c3 = sorted(set(a3) & set(full))
        res[(size, "3a-4a")] = line(f"3 actions minus 4 actions (seeds {c3[0]}-{c3[-1]})",
                                    np.array([arr(a3[s]) - arr(full[s]) for s in c3]))
        for rule in ("NeverAsk", "AlwaysAskWait"):
            res[(size, f"3a-{rule}")] = line(f"3 actions minus {rule}",
                                             np.array([arr(a3[s]) - arr(rules[f'{size}:{rule}']) for s in sorted(a3)]))

print("\n=== the pre-registered verdicts, with the crossed intervals (and the most cautious ones)")
p, lo, hi, clo, chi = res[("small", "AlwaysAskWait")]
dq = st.mean(unsafe(r) for r in arms["small_full@sel"].values())
aw = unsafe(rules["small:AlwaysAskWait"])
print(f"  H-battery, small: vs AlwaysAskWait {p * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}], cautious "
      f"[{clo * 100:+.1f}, {chi * 100:+.1f}]; unsafe {dq:.3f} vs {aw:.3f} -> "
      f"{'YES' if lo > -0.02 and dq < aw else 'NO'} (cautious: {'YES' if clo > -0.02 and dq < aw else 'NO'})")
abl = [res.get((s, "ablation")) for s in SIZES]
p, lo, hi, clo, chi = abl[0]
trend = all(abl[i][0] >= abl[i + 1][0] for i in range(2))
print(f"  H-ablation: small full minus blind {p * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}], cautious "
      f"[{clo * 100:+.1f}, {chi * 100:+.1f}] -> {'YES' if lo > 0 else 'NO'} (cautious: {'YES' if clo > 0 else 'NO'}); "
      f"gap shrinks with battery size: {'YES' if trend else 'NO'} ({', '.join(f'{a[0] * 100:+.1f}' for a in abl)})")
for rule in ("NeverAsk", "AlwaysAskWait"):
    p, lo, hi, clo, chi = res[("small", f"3a-{rule}")]
    print(f"  MVP, 3 actions minus {rule}: {p * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}], cautious "
          f"[{clo * 100:+.1f}, {chi * 100:+.1f}] -> {'above 0' if lo > 0 else 'NOT above 0'} "
          f"(cautious: {'above 0' if clo > 0 else 'NOT above 0'})")
