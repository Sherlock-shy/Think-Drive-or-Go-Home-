import csv, json
from pathlib import Path
import numpy as np
S = Path("F:/BHAMUNI/Intelligence robotics/experiments/results/sweep_small")
A = S / "_analysis"
test = {r["run"]: r for r in json.load(open(A / "eval_sweep_300_round2.json"))}

def rows(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))

print("valid success by eval (100 fixed valid maps per seed); columns = episode/1000")
runs = [f"10k_{c}_seed{s}" for c in ("base", "energy", "home4", "shield2") for s in range(3)]
allv = {}
for name in runs:
    ev = [r for r in rows(S / name / "evals.csv") if r["split"] == "valid"]
    ep = np.array([int(r["episode"]) for r in ev])
    sr = np.array([float(r["success_rate"]) for r in ev])
    ret = np.array([float(r["mean_return"]) for r in ev])
    eps = np.array([float(r["epsilon"]) for r in ev])
    allv[name] = (ep, sr, ret, eps)
    floor = eps <= 0.0500001
    first_floor = ep[floor][0]
    late = sr[ep > 2000]
    # windows
    w = lambda a, b: sr[(ep > a) & (ep <= b)].mean()
    # slope over episodes 4000-10000 (per 1000 episodes)
    m = (ep > 4000)
    slope = np.polyfit(ep[m] / 1000, sr[m], 1)[0]
    m2 = ep > 6000
    slope2 = np.polyfit(ep[m2] / 1000, sr[m2], 1)[0]
    # lag-1 autocorrelation of late valid success
    x = late - late.mean()
    ac1 = float((x[1:] * x[:-1]).sum() / (x * x).sum())
    s = json.load(open(S / name / "summary.json"))
    tr = rows(S / name / "episodes.csv")
    trs = np.array([int(r["success"]) for r in tr])
    tr_k = [trs[i:i + 1000].mean() for i in range(0, 10000, 1000)]
    print(f"{name:18s} eps floor at ep {first_floor}; valid mean (2-4k] {w(2000,4000):.3f} (4-6k] {w(4000,6000):.3f} (6-8k] {w(6000,8000):.3f} (8-10k] {w(8000,10000):.3f} | "
          f"slope 4-10k {slope*1000:+.1f} pts/1000ep  6-10k {slope2*1000:+.1f} | late sd {late.std(ddof=1):.3f} min {late.min():.2f} max {late.max():.2f} ac1 {ac1:+.2f}")
    print(f"{'':18s} valid@final {sr[-1]:.2f} ret {ret[-1]:.2f} | best_eval ep {s['best_eval']['episode']} succ {s['best_eval']['success_rate']:.2f} ret {s['best_eval']['mean_return']:.2f} | "
          f"test100(seed{name[-1]}) {s['final_eval']['success_rate']:.2f} | test300(seed0) {test[name]['success']:.3f} | train succ per 1k: {' '.join(f'{v:.2f}' for v in tr_k)}")

# pooled curve over the 12 trajectories
ep = allv[runs[0]][0]
M = np.array([allv[n][1] for n in runs])
print("\nmean valid success over 12 trajectories, per 1000-episode window:")
for a in range(0, 10000, 1000):
    m = (ep > a) & (ep <= a + 1000)
    print(f"  ({a}-{a+1000}]: {M[:, m].mean():.3f}  (sd over runs of window means {M[:, m].mean(axis=1).std(ddof=1):.3f})")
# slope per run over 4-10k, mean and sd
sl = []
for n in runs:
    e, sr = allv[n][0], allv[n][1]
    m = e > 4000
    sl.append(np.polyfit(e[m] / 1000, sr[m], 1)[0] * 100)
sl = np.array(sl)
print(f"slope of valid success, episodes 4k-10k, points per 1000 episodes: mean {sl.mean():+.2f}, sd {sl.std(ddof=1):.2f}, se {sl.std(ddof=1)/np.sqrt(len(sl)):.2f}, per-run {np.round(sl,2).tolist()}")
for c in ("base", "energy", "home4", "shield2"):
    idx = [i for i, n in enumerate(runs) if f"_{c}_" in n]
    print(f"   {c}: {sl[idx].mean():+.2f}")
