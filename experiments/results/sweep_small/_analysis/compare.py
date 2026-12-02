"""Paired comparisons from eval_ckpts.py output, with a two-level bootstrap (seeds, then maps).

python compare.py <eval.json> "<armA>@<which>" "<armB>@<which>" [more pairs as A B ...]
An arm is a run name without _seed<k>, e.g. huber10@sel vs 10k_energy@final. Seeds present in both
arms are paired (same seed = same training maps and initial weights); maps are paired by index.
A rule (NeverAsk, AskWhenClear) can be either side; it is then the same for every seed.
Prints the arm means (with seed sd) and the mean difference with a 95% two-level bootstrap interval.
"""
import json
import random
import statistics
import sys
from collections import defaultdict

rows = json.load(open(sys.argv[1], encoding="utf-8"))
by_label = {r["label"]: r for r in rows}
arms = defaultdict(dict)  # "name@which" -> {seed: per-map success list}
for label, r in by_label.items():
    if "@" not in label:
        arms[label]["rule"] = r["per_map_success"]
        continue
    run, which = label.split("@")
    name, seed = run.rsplit("_seed", 1)
    arms[f"{name}@{which}"][int(seed)] = r["per_map_success"]

rng = random.Random(0)


def describe(arm):
    vals = [sum(v) / len(v) for v in arms[arm].values()]
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return f"{statistics.mean(vals):.3f} +- {sd:.3f} (n={len(vals)})"


def diff(a, b, n_boot=4000):
    ra, rb = arms[a], arms[b]
    if "rule" in ra and "rule" in rb:
        seeds = ["rule"]
        get = lambda arm, s: arms[arm]["rule"]
    elif "rule" in rb:
        seeds = sorted(ra)
        get = lambda arm, s: arms[arm]["rule"] if arm == b else arms[arm][s]
    elif "rule" in ra:
        seeds = sorted(rb)
        get = lambda arm, s: arms[arm]["rule"] if arm == a else arms[arm][s]
    else:
        seeds = sorted(set(ra) & set(rb))
        get = lambda arm, s: arms[arm][s]
    per_seed = [[x - y for x, y in zip(get(a, s), get(b, s))] for s in seeds]
    point = statistics.mean(sum(d) / len(d) for d in per_seed)
    boots = []
    for _ in range(n_boot):
        chosen = [per_seed[rng.randrange(len(per_seed))] for _ in per_seed]
        means = []
        for d in chosen:
            n = len(d)
            means.append(sum(d[rng.randrange(n)] for _ in range(n)) / n)
        boots.append(statistics.mean(means))
    boots.sort()
    return point, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)], len(seeds)


pairs = sys.argv[2:]
for arm in sorted({p for p in pairs}):
    print(f"{arm:28s} success {describe(arm)}")
print()
for a, b in zip(pairs[0::2], pairs[1::2]):
    point, lo, hi, n = diff(a, b)
    print(f"{a:28s} - {b:28s}: {point:+.3f}  [{lo:+.3f}, {hi:+.3f}]  ({n} paired seeds)")
