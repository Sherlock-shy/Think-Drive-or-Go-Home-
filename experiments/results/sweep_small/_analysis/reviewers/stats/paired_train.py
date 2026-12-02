"""Configs with the same seed play the same training maps (same reset seeds), so their late training
episodes are paired by map. Compare success map by map."""
import csv, itertools, json
from pathlib import Path
import numpy as np
S = Path("F:/BHAMUNI/Intelligence robotics/experiments/results/sweep_small")

def load(name):
    with open(S / name / "episodes.csv", encoding="utf-8") as f:
        r = list(csv.DictReader(f))
    return (np.array([int(x["seed"]) for x in r]), np.array([int(x["success"]) for x in r]),
            np.array([x["outcome"] for x in r]), np.array([float(x["epsilon"]) for x in r]))

cfgs = ("base", "energy", "home4", "shield2")
data = {(c, s): load(f"10k_{c}_seed{s}") for c in cfgs for s in range(3)}
# ep-250 valid evals (untrained nets): NeverAsk-like?
for s in range(3):
    for c in cfgs:
        with open(S / f"10k_{c}_seed{s}" / "evals.csv", encoding="utf-8") as f:
            e = [r for r in csv.DictReader(f) if r["split"] == "valid"][0]
        print(f"seed{s} {c:7s} ep250 valid: success {e['success_rate']} calls {e['mean_llm_calls']} home_no_obj {e['n_home_no_object']} shield {e['n_shield']} updates {e['updates']}")

for lo, hi in ((6000, 10000), (8000, 10000)):
    print(f"\ntraining episodes [{lo},{hi}) (eps = 0.05), paired by map within seed:")
    for a, b in itertools.combinations(cfgs, 2):
        diffs, disc, n_all = [], [], 0
        bc = [0, 0]
        for s in range(3):
            sa, ya, _, _ = data[(a, s)]
            sb, yb, _, _ = data[(b, s)]
            assert (sa == sb).all()
            ya, yb = ya[lo:hi], yb[lo:hi]
            diffs.append(ya.mean() - yb.mean())
            disc.append((ya != yb).mean())
            bc[0] += int(((ya == 1) & (yb == 0)).sum())
            bc[1] += int(((ya == 0) & (yb == 1)).sum())
            n_all += len(ya)
        # McNemar on pooled pairs (ignores within-run autocorrelation of the policy)
        z = (bc[0] - bc[1]) / np.sqrt(bc[0] + bc[1])
        print(f"  {a:7s} - {b:7s}: per-seed diff {np.round(diffs, 3).tolist()} mean {np.mean(diffs):+.3f} | discordant {np.round(disc, 3).tolist()} | pooled McNemar b={bc[0]} c={bc[1]} z={z:+.2f} (n={n_all})")

# success per config in late training (all 3 seeds)
print()
for c in cfgs:
    v = [data[(c, s)][1][8000:].mean() for s in range(3)]
    print(f"{c:7s} train success eps 8k-10k per seed {np.round(v, 3).tolist()} mean {np.mean(v):.3f}")
