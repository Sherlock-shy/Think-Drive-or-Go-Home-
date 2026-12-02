"""Check (28 Nov, after the review of the development intervals): do the main results' crossed-interval verdicts
depend on using only 4,000 bootstrap replicates?

The review found one development interval whose lower end sits exactly at 0, so its verdict depended on the random
draws at 4,000 replicates. This script recomputes every verdict_crossed.py comparison and the wait-or-drive
verdicts at 100,000 replicates (two seeds, map weights drawn once in chunks and reused), and compares the verdicts
with the 4,000-replicate ones that verdict_crossed.py and wait_drive_stats.py print.

python experiments/results/final_recipe/_analysis/mc_check.py > experiments/results/final_recipe/_analysis/mc_check.txt
(from the repo root, tdgh env; about 3 GB of memory)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

AN = Path(__file__).resolve().parent
sys.path.insert(0, str(AN))
from crossed_boot import Crossed  # noqa: E402


class BigCrossed:
    """100,000-replicate crossed bootstrap with map weights drawn once (in chunks) and reused, like Crossed."""

    def __init__(self, n, seed, B=100_000, chunk=10_000):
        self.rng = np.random.default_rng(seed)
        self.n, self.B = n, B
        self.wm = [self.rng.multinomial(n, np.full(n, 1.0 / n), size=chunk).T.astype(np.float32)
                   for _ in range(B // chunk)]
        self.ws = {}

    def interval(self, D):
        D = np.atleast_2d(np.asarray(D, dtype=np.float64))
        S = D.shape[0]
        per = np.concatenate([(D @ w.astype(np.float64)) / self.n for w in self.wm], axis=1)  # S x B
        if S == 1:
            bs = per[0]
        else:
            if S not in self.ws:
                self.ws[S] = self.rng.multinomial(S, np.full(S, 1.0 / S), size=self.B).astype(np.float64)
            bs = (self.ws[S] * per.T).sum(axis=1) / S
        lo, hi = np.quantile(bs, [0.025, 0.975])
        return float(D.mean()), float(lo), float(hi)


BIG = {}


def big_interval(D, seed):
    n = np.atleast_2d(D).shape[1]
    if (n, seed) not in BIG:
        BIG[(n, seed)] = BigCrossed(n, seed)
    return BIG[(n, seed)].interval(D)


def excl(lo, hi):
    return "excludes 0" if lo > 0 or hi < 0 else "includes 0"


MARGIN = 0.01


def wd_verdict(p, lo, hi):
    if -MARGIN < lo and hi < MARGIN:
        return "no practical difference"
    if (lo > 0 or hi < 0) and abs(p) >= MARGIN:
        return "MATTERS"
    return "unclear"


flips = []
# ---------------- main results (verdict_crossed.py)
rows = json.load(open(AN / "eval_fresh3000.json", encoding="utf-8"))
arms, rules = defaultdict(dict), {}
for r in rows:
    if "@" in r["label"]:
        run, which = r["label"].split("@")
        name, seed = run.rsplit("_seed", 1)
        arms[f"{name}@{which}"][int(seed)] = np.asarray(r["per_map_success"], dtype=np.float64)
    else:
        rules[r["label"]] = np.asarray(r["per_map_success"], dtype=np.float64)
N = rows[0]["n_maps"]
CB = Crossed(N)
RULES = ("NeverAsk", "AskWhenClear", "AskWhenClear+home", "AskWhenClear+ideal", "AlwaysAskWait", "PeriodicAsk3",
         "ConfidenceThreshold0.5", "HandTunedRule", "AlwaysAskDrive")
comps = []
for size in ("small", "medium", "large"):
    full = arms.get(f"{size}_full@sel", {})
    seeds = sorted(full)
    for rule in RULES:
        if f"{size}:{rule}" in rules:
            comps.append((f"{size} DQN minus {rule}", np.array([full[s] - rules[f"{size}:{rule}"] for s in seeds])))
    blind = arms.get(f"{size}_blind@sel", {})
    common = sorted(set(full) & set(blind))
    if common:
        comps.append((f"{size} full minus blind", np.array([full[s] - blind[s] for s in common])))
    a3 = arms.get(f"{size}_3a@sel", {})
    if a3:
        c3 = sorted(set(a3) & set(full))
        comps.append((f"{size} 3a minus 4a", np.array([a3[s] - full[s] for s in c3])))
        for rule in ("NeverAsk", "AlwaysAskWait"):
            comps.append((f"{size} 3a minus {rule}", np.array([a3[s] - rules[f"{size}:{rule}"] for s in sorted(a3)])))
print(f"main results: {len(comps)} comparisons on {N} maps (points)")
for label, D in comps:
    p, lo, hi = CB.interval(D)
    big = [big_interval(D, sd) for sd in (101, 202)]
    v4, vb = excl(lo, hi), [excl(b[1], b[2]) for b in big]
    flag = "  <- VERDICT DEPENDS ON THE DRAW" if len({v4, *vb}) > 1 else ""
    if flag:
        flips.append(label)
    print(f"  {label:42s} {p * 100:+7.2f}  4k [{lo * 100:+.2f}, {hi * 100:+.2f}]  100k seed101 [{big[0][1] * 100:+.2f}, "
          f"{big[0][2] * 100:+.2f}]  100k seed202 [{big[1][1] * 100:+.2f}, {big[1][2] * 100:+.2f}]  {v4}{flag}")

# ---------------- wait-or-drive (wait_drive_stats.py)
wd = [json.loads(s) for s in open(AN / "wait_drive_4000.jsonl", encoding="utf-8") if s.strip()]
nets, wrules = defaultdict(dict), {}
for r in wd:
    succ = np.asarray(r["success"], dtype=np.float64)
    if r["ckpt"] == "rule":
        wrules[(r["battery"], r["variant"])] = succ
    else:
        nets[(r["battery"], r["variant"])][int(r["key"].rsplit("_seed", 1)[1])] = succ
NW = wd[0]["n_maps"]
CBW = Crossed(NW)
print(f"\nwait-or-drive: verdicts by the pre-registered 1-point rule, {NW} maps (points)")
for size in ("small", "medium", "large"):
    seeds = sorted(nets[(size, "wait")])
    pairs = [("all-wait minus all-drive", "wait", "drive")] + [(f"{v} minus as trained", v, "trained")
                                                               for v in ("wait", "drive", "flip")]
    for label, a, b in pairs:
        D = np.array([nets[(size, a)][s] - nets[(size, b)][s] for s in seeds])
        p, lo, hi = CBW.interval(D)
        big = [big_interval(D, sd) for sd in (101, 202)]
        v4, vb = wd_verdict(p, lo, hi), [wd_verdict(p, b_[1], b_[2]) for b_ in big]
        flag = "  <- VERDICT DEPENDS ON THE DRAW" if len({v4, *vb}) > 1 else ""
        if flag:
            flips.append(f"{size} {label}")
        print(f"  {size:6s} {label:28s} {p * 100:+6.2f}  4k [{lo * 100:+.2f}, {hi * 100:+.2f}]  100k [{big[0][1] * 100:+.2f}, "
              f"{big[0][2] * 100:+.2f}] / [{big[1][1] * 100:+.2f}, {big[1][2] * 100:+.2f}]  {v4}{flag}")
    D = wrules[(size, "AskWhenClear-wait")] - wrules[(size, "AskWhenClear-drive")]
    p, lo, hi = CBW.interval(D)
    big = [big_interval(D, sd) for sd in (101, 202)]
    v4, vb = wd_verdict(p, lo, hi), [wd_verdict(p, b_[1], b_[2]) for b_ in big]
    flag = "  <- VERDICT DEPENDS ON THE DRAW" if len({v4, *vb}) > 1 else ""
    if flag:
        flips.append(f"{size} rule wait minus drive")
    print(f"  {size:6s} {'rule AskWhenClear, wait minus drive':28s} {p * 100:+6.2f}  4k [{lo * 100:+.2f}, {hi * 100:+.2f}]  "
          f"100k [{big[0][1] * 100:+.2f}, {big[0][2] * 100:+.2f}] / [{big[1][1] * 100:+.2f}, {big[1][2] * 100:+.2f}]  {v4}{flag}")

print(f"\nverdicts that depend on the draw: {len(flips)}")
for f in flips:
    print("  ", f)
