"""Paired analysis on each seed's first 100 test maps: best.pt, final.pt, NeverAsk, AskWhenClear.
Map sets: seed s test maps 0-99 (s = 0, 1, 2); runs of seed s are evaluated on seed s maps."""
import itertools
import json
import math
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent  # 28 Nov: was the session scratchpad's stats folder; the same inputs are here
ck = json.loads((D / "ckpt_eval.json").read_text())
rules = json.loads((D / "rules_seeds.json").read_text())
na = {**json.loads((D / "neverask_seed1.json").read_text()), **json.loads((D / "neverask_seed02.json").read_text())}
cfgs = ("base", "energy", "home4", "shield2")
succ = lambda lst: np.array([o == "success" for o in lst], dtype=float)
N = {s: succ(na[f"seed{s}"]["per_episode"]) for s in range(3)}
W = {s: succ(rules[f"AskWhenClear/seed{s}"]["per_episode"]) for s in range(3)}
BEST = {(c, s): succ(ck[f"10k_{c}_seed{s}/best.pt"]["per_episode"]) for c in cfgs for s in range(3)}
FIN = {(c, s): succ(ck[f"10k_{c}_seed{s}/final.pt"]["per_episode"]) for c in cfgs for s in range(3)}
runs = [(c, s) for c in cfgs for s in range(3)]

print("map set means: NeverAsk", {s: N[s].mean() for s in range(3)}, " AskWhenClear", {s: W[s].mean() for s in range(3)})


def mcnemar(a, b):
    b10, b01 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    # exact two-sided binomial p
    m = b10 + b01
    if m == 0:
        return b10, b01, 1.0
    k = min(b10, b01)
    p = sum(math.comb(m, i) for i in range(0, k + 1)) / 2 ** m
    return b10, b01, min(1.0, 2 * p)


def table(name, A, Bf):
    diffs, disc = [], []
    print(f"\n{name}: per run (diff, discordant maps, exact McNemar p)")
    for r in runs:
        a, b = A(r), Bf(r)
        b10, b01, p = mcnemar(a, b)
        diffs.append(a.mean() - b.mean())
        disc.append((b10 + b01) / len(a))
        print(f"   {r[0]:7s} seed{r[1]}: {a.mean() - b.mean():+.2f}  discordant {b10 + b01:2d} ({b10}/{b01})  p {p:.3f}")
    diffs, disc = np.array(diffs), np.array(disc)
    print(f"   mean diff {diffs.mean():+.4f} sd {diffs.std(ddof=1):.4f} (t over runs {diffs.mean() / (diffs.std(ddof=1) / math.sqrt(len(diffs))):.2f}); "
          f"mean discordance {disc.mean():.3f} (range {disc.min():.2f}-{disc.max():.2f})")
    return diffs, disc


d_bf, disc_bf = table("best.pt - final.pt", lambda r: BEST[r], lambda r: FIN[r])
d_fn, disc_fn = table("final.pt - NeverAsk", lambda r: FIN[r], lambda r: N[r[1]])
d_bn, disc_bn = table("best.pt - NeverAsk", lambda r: BEST[r], lambda r: N[r[1]])
d_fw, disc_fw = table("final.pt - AskWhenClear", lambda r: FIN[r], lambda r: W[r[1]])
d_bw, disc_bw = table("best.pt - AskWhenClear", lambda r: BEST[r], lambda r: W[r[1]])
_, disc_wn = None, np.array([(W[s] != N[s]).mean() for s in range(3)])
print(f"\nAskWhenClear vs NeverAsk discordance per map set: {disc_wn.round(2).tolist()}; McNemar per set:",
      [mcnemar(W[s], N[s]) for s in range(3)], " pooled 300:", mcnemar(np.concatenate([W[s] for s in range(3)]), np.concatenate([N[s] for s in range(3)])))

# discordance between two different DQN runs (same seed, different config) on the same maps
dd = []
for s in range(3):
    for a, b in itertools.combinations(cfgs, 2):
        dd.append((FIN[(a, s)] != FIN[(b, s)]).mean())
print(f"final.pt vs final.pt of another config, same maps: mean discordance {np.mean(dd):.3f} (range {min(dd):.2f}-{max(dd):.2f})")

# ---- two-level bootstrap: resample maps within each seed's set (shared by that seed's runs) and runs within seed
rng = np.random.default_rng(1)
B = 20000


def boot(fa, fb):
    out = np.empty(B)
    for i in range(B):
        tot = []
        for s in range(3):
            idx = rng.integers(0, 100, 100)
            rs = rng.integers(0, 4, 4)
            for j in rs:
                r = (cfgs[j], s)
                tot.append(fa(r)[idx].mean() - fb(r)[idx].mean())
        out[i] = np.mean(tot)
    return out


for name, fa, fb in (("final - NeverAsk", lambda r: FIN[r], lambda r: N[r[1]]),
                     ("best - NeverAsk", lambda r: BEST[r], lambda r: N[r[1]]),
                     ("final - AskWhenClear", lambda r: FIN[r], lambda r: W[r[1]]),
                     ("best - AskWhenClear", lambda r: BEST[r], lambda r: W[r[1]]),
                     ("best - final", lambda r: BEST[r], lambda r: FIN[r])):
    bs = boot(fa, fb)
    obs = np.mean([fa(r).mean() - fb(r).mean() for r in runs])
    print(f"bootstrap {name:22s}: {obs:+.4f}  95% CI [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]  "
          f"P(<=0) {np.mean(bs <= 0):.3f}")

# ---- variance components (single run's success on n maps), from the 12 final.pt on own-seed maps
# within a seed's map set: var over runs of run success = var_true + var_interaction(n)
for lab, M in (("final", FIN), ("best", BEST)):
    v_within = np.mean([np.var([M[(c, s)].mean() for c in cfgs], ddof=1) for s in range(3)])
    # interaction noise: per-map residual Y_ri - mean_r(Y_ri) - mean_i(Y_ri) + grand, within seed set
    res_var = []
    for s in range(3):
        Y = np.array([M[(c, s)] for c in cfgs])  # 4 x 100
        R = Y - Y.mean(0, keepdims=True) - Y.mean(1, keepdims=True) + Y.mean()
        res_var.append((R ** 2).sum() / ((4 - 1) * (100 - 1)))
    v_int = np.mean(res_var) / 100  # variance of a run's mean from run x map interaction on 100 maps
    print(f"{lab}: var of run success within seed set {v_within:.5f} (sd {math.sqrt(v_within):.4f}); "
          f"interaction part on 100 maps {v_int:.5f} (sd {math.sqrt(v_int):.4f}); implied true run sd "
          f"{math.sqrt(max(v_within - v_int, 0)):.4f}; per-map interaction variance {np.mean(res_var):.3f}")
