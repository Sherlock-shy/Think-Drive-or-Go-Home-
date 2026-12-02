import csv, json, math, itertools
from pathlib import Path
import numpy as np
S = Path("F:/BHAMUNI/Intelligence robotics/experiments/results/sweep_small")
A = S / "_analysis"
T = {r["run"]: r for r in json.load(open(A / "eval_sweep_300_round2.json"))}
B = json.load(open(A / "baselines_test300.json"))["results"]
n = 300
p_never = B["small/NeverAsk"]["summary"]["success_rate"]


def valid_at(name, ep):
    with open(S / name / "evals.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == "valid" and int(r["episode"]) == ep:
                return float(r["success_rate"]), float(r["mean_return"])


def corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(np.corrcoef(x, y)[0, 1])


cfgs = ("base", "energy", "home4", "shield2")
rng = np.random.default_rng(0)

# ---------- one-way ANOVA on test300 success, 4 configs x 3 seeds at 10k
Y = np.array([[T[f"10k_{c}_seed{s}"]["success"] for s in range(3)] for c in cfgs])
grand = Y.mean()
ss_b = 3 * ((Y.mean(1) - grand) ** 2).sum()
ss_w = ((Y - Y.mean(1, keepdims=True)) ** 2).sum()
F = (ss_b / 3) / (ss_w / 8)
print(f"10k configs: means {np.round(Y.mean(1), 3).tolist()} sds {np.round(Y.std(1, ddof=1), 3).tolist()}")
print(f"one-way ANOVA: F = {F:.3f} (df 3, 8); pooled within-config sd {math.sqrt(ss_w / 8):.4f}; "
      f"all-12 sd {Y.std(ddof=1):.4f}; grand mean {grand:.4f}")
flat = Y.ravel()


def fstat(v):
    g = v.reshape(4, 3)
    ssb = 3 * ((g.mean(1) - g.mean()) ** 2).sum()
    ssw = ((g - g.mean(1, keepdims=True)) ** 2).sum()
    return (ssb / 3) / (ssw / 8)


perm = np.array([fstat(rng.permutation(flat)) for _ in range(20000)])
print(f"permutation p(F >= observed) = {(perm >= F).mean():.3f}")
seed_means = Y.mean(0)
ss_s = 4 * ((seed_means - grand) ** 2).sum()
ss_res = ss_w - ss_s
print(f"seed means {np.round(seed_means, 3).tolist()}; seed effect F = {(ss_s / 2) / (ss_res / 6):.2f} (df 2, 6)")

# ---------- every run vs NeverAsk on the same 300 maps
d = np.array([T[f"10k_{c}_seed{s}"]["success"] - p_never for c in cfgs for s in range(3)])
se = d.std(ddof=1) / math.sqrt(12)
print(f"\n12 trajectories @10k minus NeverAsk ({p_never:.3f}): mean {d.mean():+.4f}, sd {d.std(ddof=1):.4f}, "
      f"se {se:.4f}, t = {d.mean() / se:.2f}; below {int((d < -1e-9).sum())}, tie {int((abs(d) < 1e-9).sum())}, "
      f"above {int((d > 1e-9).sum())}")
p_awc = B["small/AskWhenClear"]["summary"]["success_rate"]
print(f"   vs AskWhenClear ({p_awc:.3f}): mean {d.mean() + p_never - p_awc:+.4f}")
for name, p in (("NeverAsk", p_never), ("AskWhenClear", p_awc), ("DQN 0.61", 0.61)):
    s1 = math.sqrt(p * (1 - p) / n)
    print(f"binomial se, {name}: 300 maps {s1:.4f} (95% CI +-{1.96 * s1:.3f}); 100 maps +-{1.96 * math.sqrt(p * (1 - p) / 100):.3f}; "
          f"1000 maps +-{1.96 * math.sqrt(p * (1 - p) / 1000):.3f}")
for name, k in (("AskWhenClear - NeverAsk", round((p_awc - p_never) * n)),
                ("AWC+ideal - AWC", round((B["small/AskWhenClear+ideal"]["summary"]["success_rate"] - p_awc) * n)),
                ("NeverAsk - AWC+return", round((p_never - B["small/AskWhenClear+return"]["summary"]["success_rate"]) * n))):
    zs = ", ".join(f"{m}: {k / math.sqrt(m):.2f}" for m in (k, 2 * k, 30, 45, 60, 90) if m >= k)
    print(f"{name}: net {k} maps; McNemar z if this many discordant maps = {zs}")

# ---------- correlations across the 12 trajectories at 10k
names10 = [f"10k_{c}_seed{s}" for c in cfgs for s in range(3)]
succ = [T[k]["success"] for k in names10]
none_rate = [T[k]["ask_rate"].get("none") or 0 for k in names10]
calls = [T[k]["calls"] for k in names10]
home = [T[k]["endings"].get("home_no_object", 0) for k in names10]
shield = [T[k]["endings"].get("shield", 0) for k in names10]
dead = [T[k]["endings"].get("battery_dead", 0) for k in names10]
print(f"\ncorr(success, no-clue ask rate) = {corr(succ, none_rate):+.2f}; corr(success, calls) = {corr(succ, calls):+.2f}; "
      f"corr(success, home_no_object) = {corr(succ, home):+.2f}")
r0 = corr(succ, none_rate)
pr = np.array([corr(succ, rng.permutation(none_rate)) for _ in range(20000)])
print(f"   permutation p(|r| >= {abs(r0):.2f}) = {(np.abs(pr) >= abs(r0)).mean():.3f}")
r1 = corr(succ, calls)
pr1 = np.array([corr(succ, rng.permutation(calls)) for _ in range(20000)])
print(f"   permutation p(|r| >= {abs(r1):.2f}) for calls = {(np.abs(pr1) >= abs(r1)).mean():.3f}")
sl = np.polyfit(none_rate, succ, 1)
print(f"   success = {sl[1]:.3f} + {sl[0]:.3f} * no-clue ask rate ({sl[0] * 0.1:+.3f} per 10 points of no-clue asking)")
sl2 = np.polyfit(calls, succ, 1)
print(f"   success = {sl2[1]:.3f} + {sl2[0]:.3f} * calls/episode")
for k, s_, r_, c_, h_, sh_, de_ in sorted(zip(names10, succ, none_rate, calls, home, shield, dead), key=lambda t: t[2]):
    print(f"   {k:18s} no-clue ask {r_:.3f} calls {c_:.2f} success {s_:.3f} home {h_} shield {sh_} dead {de_}")

base_r = [T[f"10k_base_seed{s}"]["ask_rate"]["none"] for s in range(3)]
en_r = [T[f"10k_energy_seed{s}"]["ask_rate"]["none"] for s in range(3)]
cost_r = [T[f"10k_{c}_seed{s}"]["ask_rate"]["none"] for c in ("energy", "home4", "shield2") for s in range(3)]


def welch(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return (a.mean() - b.mean()) / math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))


print(f"\nno-clue ask rate: 10k base {np.round(base_r, 3).tolist()} mean {np.mean(base_r):.3f} | 10k energy "
      f"{np.round(en_r, 3).tolist()} mean {np.mean(en_r):.3f} | Welch t {welch(base_r, en_r):.2f}")
print(f"   all 9 energy-cost runs: mean {np.mean(cost_r):.3f} (sd {np.std(cost_r, ddof=1):.3f}); Welch t base vs these {welch(base_r, cost_r):.2f}")
allv = base_r + en_r
obs = np.mean(base_r) - np.mean(en_r)
cnt = tot = 0
for idx in itertools.combinations(range(6), 3):
    a = [allv[i] for i in idx]
    b = [allv[i] for i in range(6) if i not in idx]
    tot += 1
    cnt += abs(np.mean(a) - np.mean(b)) >= abs(obs) - 1e-12
print(f"   exact permutation p (base vs energy, 3 v 3) = {cnt}/{tot} = {cnt / tot:.2f}")

# ---------- 4k vs 10k: the same trajectories (4k runs are exact prefixes of the 10k runs)
print("\n4k vs 10k checkpoints of the SAME trajectory (test300; valid@ckpt on the seed's 100 valid maps):")
dt, dv = [], []
for c in ("base", "energy"):
    for s in range(3):
        t4, t10 = T[f"4k_{c}_seed{s}"]["success"], T[f"10k_{c}_seed{s}"]["success"]
        v4, v10 = valid_at(f"10k_{c}_seed{s}", 4000)[0], valid_at(f"10k_{c}_seed{s}", 10000)[0]
        dt.append(t10 - t4)
        dv.append(v10 - v4)
        print(f"   {c:6s} seed{s}: test300 {t4:.3f} -> {t10:.3f} ({t10 - t4:+.3f}) | valid {v4:.2f} -> {v10:.2f} ({v10 - v4:+.2f})")
dt = np.array(dt)
print(f"   mean test change {dt.mean():+.3f} sd {dt.std(ddof=1):.3f} t {dt.mean() / (dt.std(ddof=1) / math.sqrt(6)):.2f} (df 5); "
      f"corr(d valid, d test) {corr(dv, dt):+.2f}")

# ---------- valid@ckpt vs test300 within seed; independent test100 (seed s maps) vs test300
print("\nwithin-seed: valid score of a checkpoint vs its test300 score")
rows = []
for s in range(3):
    for c in cfgs:
        for ep, pref in ((10000, "10k"), (4000, "4k")):
            if pref == "4k" and c not in ("base", "energy"):
                continue
            name = f"{pref}_{c}_seed{s}"
            v = valid_at(f"10k_{c}_seed{s}", ep)[0]
            sm = json.load(open(S / name / "summary.json"))
            rows.append((s, v, T[name]["success"], sm["final_eval"]["success_rate"]))
rows = np.array(rows)
for s in range(3):
    m = rows[:, 0] == s
    extra = f"; corr(test100 seed{s} maps, test300 seed0 maps) = {corr(rows[m, 3], rows[m, 2]):+.2f}" if s else ""
    print(f"   seed{s}: corr(valid, test300) = {corr(rows[m, 1], rows[m, 2]):+.2f} (n={int(m.sum())}){extra}")
cen = lambda col, seeds: np.concatenate([rows[rows[:, 0] == s, col] - rows[rows[:, 0] == s, col].mean() for s in seeds])
print(f"   pooled within-seed corr(valid100, test300) = {corr(cen(1, (0, 1, 2)), cen(2, (0, 1, 2))):+.2f} (n={len(rows)}); "
      f"corr(test100 own-seed maps, test300) seeds 1-2 = {corr(cen(3, (1, 2)), cen(2, (1, 2))):+.2f} (n={int((rows[:, 0] > 0).sum())})")
print("   per checkpoint (seed, valid100, test300, test100):")
for r in rows:
    print("     ", np.round(r, 3).tolist())
