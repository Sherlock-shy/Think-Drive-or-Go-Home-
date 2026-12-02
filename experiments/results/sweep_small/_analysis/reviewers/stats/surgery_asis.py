"""Use the finished surgery's as_is rows (500 seed-0 test maps) for evaluation statistics only:
DQN final.pt vs NeverAsk / AskWhenClear, split into maps 0-299 (eval_sweep) and 300-499 (fresh),
discordance, two-level bootstrap, variance components."""
import json
import math
from pathlib import Path

import numpy as np

A = Path("F:/BHAMUNI/Intelligence robotics/experiments/results/sweep_small/_analysis")
rows = json.load(open(A / "surgery_500.json", encoding="utf-8"))
succ = {}
for r in rows:
    if r["variant"] == "as_is":
        name = r["policy"].replace("\\", "/")
        name = name.split("/")[-2] if "/" in name else name
        succ[name] = np.array([e["outcome"] == "success" for e in r["episodes"]], float)
N, W = succ.pop("NeverAsk"), succ.pop("AskWhenClear")
runs = sorted(succ)
print("runs:", runs, "maps:", len(N))
for lo, hi in ((0, 300), (300, 500), (0, 500)):
    d = np.array([succ[r][lo:hi].mean() - N[lo:hi].mean() for r in runs])
    dw = np.array([succ[r][lo:hi].mean() - W[lo:hi].mean() for r in runs])
    print(f"maps {lo}-{hi - 1}: NeverAsk {N[lo:hi].mean():.3f} AWC {W[lo:hi].mean():.3f} DQN mean {np.mean([succ[r][lo:hi].mean() for r in runs]):.3f} | "
          f"DQN-NeverAsk {d.mean():+.4f} (runs below {int((d < 0).sum())}/6) | DQN-AWC {dw.mean():+.4f} (runs below {int((dw < 0).sum())}/6)")
disc_n = np.mean([(succ[r] != N).mean() for r in runs])
disc_w = np.mean([(succ[r] != W).mean() for r in runs])
disc_rr = np.mean([(succ[a] != succ[b]).mean() for i, a in enumerate(runs) for b in runs[i + 1:]])
print(f"discordance on 500 maps: DQN vs NeverAsk {disc_n:.3f}, DQN vs AWC {disc_w:.3f}, DQN run vs DQN run {disc_rr:.3f}, "
      f"AWC vs NeverAsk {(W != N).mean():.3f}")
rng = np.random.default_rng(3)
Y = np.array([succ[r] for r in runs])  # 6 x 500
for lab, ref in (("NeverAsk", N), ("AskWhenClear", W)):
    bs = []
    for _ in range(20000):
        idx = rng.integers(0, 500, 500)
        rr = rng.integers(0, 6, 6)
        bs.append(Y[rr][:, idx].mean() - ref[idx].mean())
    bs = np.array(bs)
    print(f"DQN final.pt (6 runs) - {lab} on 500 maps: {Y.mean() - ref.mean():+.4f}, two-level bootstrap 95% CI "
          f"[{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}], P(<=0) {np.mean(bs <= 0):.3f}")
# variance components on 500 maps
R = Y - Y.mean(0, keepdims=True) - Y.mean(1, keepdims=True) + Y.mean()
s2_int = (R ** 2).sum() / ((6 - 1) * (500 - 1))
v_runs = Y.mean(1).var(ddof=1)
print(f"run success sd {math.sqrt(v_runs):.4f}; per-map interaction variance {s2_int:.3f} -> on 500 maps sd {math.sqrt(s2_int / 500):.4f}; "
      f"implied true run sd {math.sqrt(max(v_runs - s2_int / 500, 0)):.4f}")
dN = Y.mean(0) - N  # per-map difference of the 6-run mean
print(f"per-map variance of (6-run mean - NeverAsk): {dN.var(ddof=1):.3f} -> s2_D ~ {dN.var(ddof=1) - s2_int / 6:.3f}; "
      f"vs AWC: {(Y.mean(0) - W).var(ddof=1) - s2_int / 6:.3f}")
