import csv
import json
import math
from pathlib import Path

import numpy as np

S = Path("F:/BHAMUNI/Intelligence robotics/experiments/results/sweep_small")
cfgs = ("base", "energy", "home4", "shield2")
late_sd, resid_sd, slopes, best_ep, diffs1 = {}, {}, {}, {}, {}
for c in cfgs:
    for s in range(3):
        name = f"10k_{c}_seed{s}"
        with open(S / name / "evals.csv", encoding="utf-8") as f:
            ev = [r for r in csv.DictReader(f) if r["split"] == "valid"]
        ep = np.array([int(r["episode"]) for r in ev], float)
        sr = np.array([float(r["success_rate"]) for r in ev])
        m = ep > 4000
        coef = np.polyfit(ep[m] / 1000, sr[m], 1)
        res = sr[m] - np.polyval(coef, ep[m] / 1000)
        late_sd[name] = sr[m].std(ddof=1)
        resid_sd[name] = res.std(ddof=2)
        slopes[name] = coef[0] * 100
        d1 = np.diff(sr[m])
        diffs1[name] = d1
        best_ep[name] = json.loads((S / name / "summary.json").read_text())["best_eval"]["episode"]
rs = np.array(list(resid_sd.values()))
print(f"valid success (fixed 100 maps), episodes 4k-10k: detrended sd per run mean {rs.mean():.3f} (range {rs.min():.3f}-{rs.max():.3f})")
alld = np.concatenate(list(diffs1.values()))
print(f"change between consecutive evals (250 episodes apart): sd {alld.std(ddof=1):.3f}, mean |change| {np.abs(alld).mean():.3f}, "
      f"share of |change| >= 0.05: {(np.abs(alld) >= 0.05 - 1e-9).mean():.2f}, >= 0.10: {(np.abs(alld) >= 0.10 - 1e-9).mean():.2f}")
for grp, members in (("energy+shield2", [n for n in slopes if "_energy_" in n or "_shield2_" in n]),
                     ("base+home4", [n for n in slopes if "_base_" in n or "_home4_" in n])):
    v = np.array([slopes[n] for n in members])
    print(f"slope (points per 1000 episodes, 4k-10k) {grp}: {np.round(v, 2).tolist()} mean {v.mean():+.2f} "
          f"se {v.std(ddof=1) / math.sqrt(len(v)):.2f} t {v.mean() / (v.std(ddof=1) / math.sqrt(len(v))):.2f}")
be = np.array(list(best_ep.values()))
print(f"best.pt episodes: {sorted(be.astype(int).tolist())}; in the last third (>6667): {(be > 6667).sum()}/12 "
      f"(binomial P(X>=k | p=0.34) = {sum(math.comb(12, j) * 0.34 ** j * 0.66 ** (12 - j) for j in range((be > 6667).sum(), 13)):.3f})")
# interaction noise expected on 100 maps between two checkpoints with discordance d
for d in (0.135, 0.17):
    print(f"if two checkpoints disagree on {d:.0%} of maps, the sd of their success difference on 100 maps is {math.sqrt(d / 100):.3f}")
